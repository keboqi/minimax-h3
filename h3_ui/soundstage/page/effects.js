import {
  clearWebGPU,
  destroyWebGPUCanvas,
  gpuStatus,
  probeWebGPU,
  renderWebGPU,
  renderWebGPULayers,
  warmWebGPUAssets,
} from "./effects_webgpu.js";
import {
  ATMO_IDS,
  LIGHT_IDS,
  camMoves,
  clamp01,
  diopterLerp,
  pointerEngaged,
  round3,
  round6,
  smootherstep,
} from "./effects_presets.js";
import {blendLayer2D, paintLayer2D, paintTransition2D, withComposite} from "./effects_canvas2d.js";

// Animation derives from media time: pausing freezes it; seeking reconstructs it.
const easeInOut = (p) => 0.5 - 0.5 * Math.cos(Math.PI * clamp01(p));

const IDENTITY_CAMERA = Object.freeze({ tx: 0, ty: 0, scale: 1, shake: 0, angle: 0, blur: 0 });
const STATIC_FRAME = Object.freeze({...IDENTITY_CAMERA, orbitX: 0, orbitY: 0, css: "none", filter: "none"});

function rackBlurDecay(p, t) {
  const time = t ?? p * 4;
  if (time < 0 || time >= 1.1) return 0;
  if (time <= 0.08) return 1;
  return round6(1 - smootherstep((time - 0.08) / 1.02));
}

function zoomMove(startScale, deltaScale, orbitXScale, orbitYScale) {
  return (p) => {
    const e = easeInOut(p);
    const scale = round6(startScale + e * deltaScale);
    const cssScale = round3(scale);
    const arc = Math.sin(Math.PI * p);
    return {
      css: `scale(${cssScale})`,
      tx: 0, ty: 0, scale, shake: 0, angle: 0, blur: 0,
      orbitX: round6(arc * orbitXScale),
      orbitY: round6(arc * orbitYScale),
    };
  };
}

function panHorizontal(dir) {
  return (p) => {
    const e = easeInOut(p);
    const tx = round6(dir * (-3 + e * 6));
    const arc = Math.sin(Math.PI * p);
    const ty = round6(-arc * 0.42);
    const scale = round6(1.08 + arc * 0.015);
    const angle = round6(dir * arc * 0.22);
    const orbitX = round6(dir * (-0.72 + e * 1.44));
    const orbitY = round6(-arc * 0.16);
    const cssTx = round3(tx), cssTy = round3(ty), cssScale = round3(scale), cssAngle = round3(angle);
    const css = Math.abs(cssTy) < 0.001
      ? `translateX(${cssTx}%) scale(${cssScale})`
      : `translate(${cssTx}%, ${cssTy}%) rotate(${cssAngle}deg) scale(${cssScale})`;
    return { css, tx, ty, scale, shake: 0, angle, blur: 0, orbitX, orbitY };
  };
}

function panVertical(dir) {
  return (p) => {
    const e = easeInOut(p);
    const ty = round6(dir * (-3 + e * 6));
    const arc = Math.sin(Math.PI * p);
    const tx = round6(dir * arc * 0.36);
    const scale = round6(1.08 + arc * 0.015);
    const orbitX = round6(dir * arc * 0.24);
    const orbitY = round6(dir * (0.68 - e * 1.36));
    const cssTx = round3(tx), cssTy = round3(ty), cssScale = round3(scale);
    const css = Math.abs(cssTx) < 0.001
      ? `translateY(${cssTy}%) scale(${cssScale})`
      : `translate(${cssTx}%, ${cssTy}%) scale(${cssScale})`;
    return { css, tx, ty, scale, shake: 0, angle: 0, blur: 0, orbitX, orbitY };
  };
}

// Single source of truth for 3D camera kinematics; drives both CSS transforms and WebGPU 3D viewpoint parallax / focus coupling.
const CAMERA_MOVES = {
  push_in: zoomMove(1, 0.08, 0.44, -0.16),
  pull_out: zoomMove(1.08, -0.08, -0.44, 0.15),
  pan_left: panHorizontal(-1),
  pan_right: panHorizontal(1),
  pan_up: panVertical(1),
  pan_down: panVertical(-1),
  subtle_sway: (p, t) => {
    const time = t ?? p * 4;
    const tx = round6(Math.sin(time * 0.78) * 0.65 + Math.sin(time * 1.43) * 0.25 + Math.sin(time * 0.37) * 0.16);
    const ty = round6(Math.cos(time * 0.57) * 0.38 + Math.cos(time * 1.19) * 0.17);
    const angle = round6(Math.sin(time * 0.48) * 0.28 + Math.sin(time * 1.12) * 0.10);
    const orbitX = round6(Math.sin(time * 0.72) * 0.50 + Math.sin(time * 1.31) * 0.18);
    const orbitY = round6(Math.cos(time * 0.54) * 0.28 + Math.cos(time * 1.09) * 0.12);
    const cssTx = round3(tx), cssTy = round3(ty), cssAngle = round3(angle);
    const css = Math.abs(cssAngle) < 0.001
      ? `translate(${cssTx}%, ${cssTy}%) scale(1.04)`
      : `rotate(${cssAngle}deg) translate(${cssTx}%, ${cssTy}%) scale(1.04)`;
    return { css, tx, ty, scale: 1.04, shake: 0, angle, blur: 0, orbitX, orbitY };
  },
  impact_shake: (p, t) => {
    const time = t ?? p * 4;
    if (time < 0 || time >= 0.45) {
      return { css: "scale(1)", tx: 0, ty: 0, scale: 1, shake: 0, angle: 0, blur: 0, orbitX: 0, orbitY: 0 };
    }
    const decay = Math.pow(1 - time / 0.45, 2);
    const snap = Math.exp(-time * 6.5);
    const tx = round6((Math.sin(time * 54) * 1.35 + Math.sin(time * 91) * 0.50) * decay);
    const ty = round6((Math.cos(time * 43) * 0.78 + Math.cos(time * 77) * 0.32) * decay);
    const angle = round6((Math.sin(time * 38) * 1.25 + Math.sin(time * 67) * 0.45) * snap * decay);
    const scale = round6(1 + 0.03 * decay);
    const orbitX = round6(Math.sin(time * 48) * 0.85 * decay);
    const orbitY = round6(Math.cos(time * 41) * 0.55 * decay);
    const cssTx = round3(tx), cssTy = round3(ty), cssAngle = round3(angle), cssScale = round3(scale);
    const css = Math.abs(cssAngle) < 0.001
      ? `translate(${cssTx}%, ${cssTy}%) scale(${cssScale})`
      : `translate(${cssTx}%, ${cssTy}%) rotate(${cssAngle}deg) scale(${cssScale})`;
    return { css, tx, ty, scale, shake: round6(decay), angle, blur: 0, orbitX, orbitY };
  },
  dutch_tilt: (p) => {
    const e = easeInOut(p);
    const angle = round6(-1.5 + e * 3);
    const scale = round6(1.04 + e * 0.048);
    const arc = Math.sin(Math.PI * p);
    const tx = round6(arc * 0.55);
    const ty = round6(-arc * 0.25);
    const orbitX = round6(-0.55 + e * 1.10);
    const orbitY = round6(-arc * 0.24);
    const cssTx = round3(tx), cssTy = round3(ty), cssAngle = round3(angle), cssScale = round3(scale);
    const css = Math.abs(cssTx) < 0.001
      ? `rotate(${cssAngle}deg) scale(${cssScale})`
      : `translate(${cssTx}%, ${cssTy}%) rotate(${cssAngle}deg) scale(${cssScale})`;
    return { css, tx, ty, scale, shake: 0, angle, blur: 0, orbitX, orbitY };
  },
  rack_focus: (p, t) => {
    const e = easeInOut(p);
    const scale = round6(1.055 - e * 0.055);
    const ty = round6(-Math.sin(Math.PI * p) * 0.24);
    const orbitX = round6(-0.34 + e * 0.68);
    const orbitY = round6(-Math.sin(Math.PI * p) * 0.18);
    const cssTy = round3(ty), cssScale = round3(scale);
    const css = Math.abs(cssTy) < 0.001 ? `scale(${cssScale})` : `translateY(${cssTy}%) scale(${cssScale})`;
    return { css, tx: 0, ty, scale, shake: 0, angle: 0, blur: rackBlurDecay(p, t), orbitX, orbitY };
  },
  look_3d: (p) => {
    const e = easeInOut(p);
    const arc = Math.sin(Math.PI * p);
    const tx = round6(-0.40 + e * 0.80);
    const ty = round6(-arc * 0.16);
    const scale = round6(1.02 + arc * 0.015);
    const angle = round6((e - 0.5) * 0.32);
    const orbitX = round6(-0.92 + e * 1.84);
    const orbitY = round6(-arc * 0.30);
    const css = `translate(${round3(tx)}%, ${round3(ty)}%) rotate(${round3(angle)}deg) scale(${round3(scale)})`;
    return { css, tx, ty, scale, shake: 0, angle, blur: 0, orbitX, orbitY };
  },
  dolly_focus: (p) => {
    const e = easeInOut(p);
    const arc = Math.sin(Math.PI * p);
    const tx = round6(-0.32 + e * 0.64);
    const ty = round6(-arc * 0.15);
    const scale = round6(1.01 + e * 0.045);
    const orbitX = round6(-0.74 + e * 1.48);
    const orbitY = round6(-arc * 0.24);
    const css = `translate(${round3(tx)}%, ${round3(ty)}%) scale(${round3(scale)})`;
    return { css, tx, ty, scale, shake: 0, angle: 0, blur: 0, orbitX, orbitY };
  },
};

export const CAMERA_IMPULSE_PRESETS = new Set(["impact_shake"]);

export const PRESET_ALIASES = Object.freeze({
  warm_glow: Object.freeze({ canonical: "light_3d", defaults: Object.freeze({ color: "warm", light_level: "balanced", light_motion: "steady" }) }),
  flicker: Object.freeze({ canonical: "light_3d", defaults: Object.freeze({ color: "fire", light_level: "dramatic", light_motion: "flicker" }) }),
  cold_tint: Object.freeze({ canonical: "env_light", defaults: Object.freeze({ color: "moonlight", light_level: "balanced", light_motion: "steady" }) }),
  rack_focus: Object.freeze({ canonical: "dolly_focus", defaults: Object.freeze({ focus_pull: "rack_in" }) }),
});

export function canonicalizeEffectLayer(layer) {
  if (!layer || typeof layer !== "object") return layer;
  const alias = PRESET_ALIASES[layer.preset];
  if (!alias) return { ...layer };
  return { ...alias.defaults, ...layer, preset: alias.canonical, alias_of: layer.preset };
}

export function normalizeEffectLayers(effectsOrLayers, { resolveAliases = false } = {}) {
  if (!Array.isArray(effectsOrLayers) || !effectsOrLayers.length) return [];
  const layers = effectsOrLayers.map((entry) =>
    typeof entry === "string" ? { preset: entry, mode: "full_frame" } : { mode: "full_frame", ...entry }
  );
  return resolveAliases ? layers.map(canonicalizeEffectLayer) : layers;
}

function formatComposedCameraCss(tx, ty, angle, scale) {
  const cssTx = round3(tx), cssTy = round3(ty), cssAngle = round3(angle), cssScale = round3(scale);
  if (Math.abs(cssTx) < 0.001 && Math.abs(cssTy) < 0.001 && Math.abs(cssAngle) < 0.001) {
    return `scale(${cssScale})`;
  }
  if (Math.abs(cssAngle) < 0.001) {
    return `translate(${cssTx}%, ${cssTy}%) scale(${cssScale})`;
  }
  return `translate(${cssTx}%, ${cssTy}%) rotate(${cssAngle}deg) scale(${cssScale})`;
}

function evaluateCamera(effects, progress, seconds, cueSeconds = seconds) {
  const p = clamp01(progress);
  const baseMove = effects?.find?.((id) => !CAMERA_IMPULSE_PRESETS.has(id) && Object.hasOwn(CAMERA_MOVES, id));
  const hasShake = Boolean(effects?.includes?.("impact_shake"));
  if (!baseMove && !hasShake) return null;
  if (!baseMove) return CAMERA_MOVES.impact_shake(p, cueSeconds);
  const base = CAMERA_MOVES[baseMove](p, seconds);
  if (!hasShake) return base;
  const imp = CAMERA_MOVES.impact_shake(p, cueSeconds);
  if (!imp.shake) return base;
  const tx = round6(base.tx + imp.tx);
  const ty = round6(base.ty + imp.ty);
  const scale = round6(base.scale * imp.scale);
  const angle = round6(base.angle + imp.angle);
  const orbitX = round6((base.orbitX || 0) + (imp.orbitX || 0));
  const orbitY = round6((base.orbitY || 0) + (imp.orbitY || 0));
  return {
    css: formatComposedCameraCss(tx, ty, angle, scale),
    tx, ty, scale,
    shake: imp.shake,
    angle,
    blur: base.blur,
    orbitX,
    orbitY,
  };
}

export function cameraFrame(effects, progress, seconds, cueSeconds = seconds) {
  const camera = evaluateCamera(effects, progress, seconds, cueSeconds);
  if (!camera) return STATIC_FRAME;
  return {...camera, filter: camera.blur > 0 ? `blur(${round3(camera.blur * 4.5)}px)` : "none"};
}

export function cameraTransform(effects, progress, seconds, cueSeconds = seconds) {
  return evaluateCamera(effects, progress, seconds, cueSeconds)?.css ?? "none";
}

export function cameraFilter(effects, progress, seconds, cueSeconds = seconds) {
  return cameraFrame(effects, progress, seconds, cueSeconds).filter;
}

export function cameraMotion(effects, progress, seconds, cueSeconds = seconds) {
  const evaluated = evaluateCamera(effects, progress, seconds, cueSeconds);
  if (!evaluated) return { ...IDENTITY_CAMERA };
  const { tx, ty, scale, shake, angle, blur } = evaluated;
  return { tx, ty, scale, shake, angle, blur };
}

const atmosphereEffects = new Set(Object.keys(ATMO_IDS));
const lightEffects = new Set(Object.keys(LIGHT_IDS));

export function effectTrack(h, {shots, presets, place, pick, picked, onDoubleClick = null}) {
  const clips = shots.filter((shot) => shot.effects?.length).map((shot) => {
    const label = shot.effects.map((id) => presets?.[id]?.label || id).join(" · ");
    const title = onDoubleClick ? `Shot ${shot.index + 1} · ${label} · double-click to view in Shots` : `Shot ${shot.index + 1} · ${label}`;
    return h("button", {
      type: "button", class: "clip effect-clip", "data-shot": shot.index,
      "aria-label": title, "aria-pressed": picked == null ? null : String(shot.index === picked),
      title, style: place(shot.start, shot.end),
      onclick: (event) => { event.stopPropagation(); pick(shot); },
      ondblclick: onDoubleClick ? (event) => {
        event.stopPropagation();
        event.preventDefault();
        window.getSelection()?.removeAllRanges();
        onDoubleClick(shot);
      } : null,
    }, h("span", {}, label));
  });
  return clips.length ? {
    name: h("span", {class: "lane-name effect-lane-name"}, "Visual effects"),
    lane: h("div", {class: "lane effect-lane", role: "group", "aria-label": "Visual effects track"}, clips),
  } : null;
}

export function effectsEnabled(video, reducedMotion) {
  return video.effects_enabled !== false && (!reducedMotion || video.effects_override_reduced_motion === true);
}

export function lastAtOrBefore(items, time, startOf) {
  let low = 0, high = items.length;
  while (low < high) {
    const mid = Math.floor((low + high) / 2);
    if (startOf(items[mid]) <= time) low = mid + 1;
    else high = mid;
  }
  return low - 1;
}

const timestamp = (time) => time;
const SETTLED_CUE_SECONDS = 1;
const FOCUS_PULL_SECONDS = 0.85;
const cueTimeOf = (cue) => cue.time;

const LOUD_IMPACT_RE = /\b(thunder|lightning|explosion|blast|crash|shatter|smash|slam|gunshot|shot|bang|boom|punch|strike|hit|impact|thud|roar|cannon|bolt|crack)\b|(雷|爆炸|轰|碎|砸|撞|枪|炮|劈|震|击)/i;
const SUBTLE_FOLEY_RE = /\b(footsteps?|steps?|walk(?:ing)?|cloth|rustl(?:e|ing)|fabric|breath(?:ing|e)?|sigh(?:ing)?|inhale|exhale|whisper|page|paper|book|turn(?:ing)?|cup|glass|sip|pour|tea|coffee|key(?:s|board)?|typ(?:e|ing)|click|tick(?:ing)?|clock|drip(?:ping)?|water\s*drop|pen|scribbl|chair|creak|birds?|chirp|cricket|wind|breeze|rain\s*ambience|hum|murmur)\b|(脚步|衣袖|摩擦|呼吸|叹气|叹息|翻页|书页|茶杯|水滴|滴答|键盘|轻声|低语|鸟鸣|微风)/i;
const THUNDER_SOUND_RE = /\b(thunder(?:clap|storm|bolt)?|lightning(?:\s*bolt|\s*strike)?|peal\s+of\s+thunder|storm\s+crack)\b|(雷声|惊雷|闷雷|雷鸣|闪电|霹雳|打雷)/i;

export function isSubtleFoleySound(sound) {
  if (!sound) return false;
  const label = `${sound.name || ""} ${sound.description || ""}`.replace(/[_-]+/g, " ").trim();
  if (label && LOUD_IMPACT_RE.test(label)) return false;
  if (label && SUBTLE_FOLEY_RE.test(label)) return true;
  const vol = Number(sound.volume);
  return Number.isFinite(vol) && vol < 0.72;
}

export function isThunderSound(sound) {
  if (!sound || sound.loop) return false;
  const label = `${sound.name || ""} ${sound.description || ""}`.replace(/[_-]+/g, " ").trim();
  return Boolean(label && THUNDER_SOUND_RE.test(label));
}

export function effectCues(shots, sounds) {
  const nonLoop = (sounds || []).filter((sound) => sound?.start != null && !sound.loop && Number.isFinite(Number(sound.start)));
  const onsets = nonLoop
    .filter((sound) => !isSubtleFoleySound(sound))
    .map((sound) => Number(sound.start))
    .sort((a, b) => a - b);
  const thunderOnsets = nonLoop
    .filter(isThunderSound)
    .map((sound) => Number(sound.start))
    .sort((a, b) => a - b);
  let lastFlash = -Infinity;
  let lastLightning = -Infinity;
  return shots.map(({start, end, effects, effect_layers: layers}) => {
    const hasPreset = (id) => Boolean(effects?.includes?.(id) || layers?.some?.((l) => l?.preset === id || l?.impulse === id));
    const shake = hasPreset("impact_shake");
    const flash = hasPreset("flash");
    const lightning = hasPreset("lightning");
    const candidates = shake || flash ? [start] : [];
    if (candidates.length) {
      for (let i = lastAtOrBefore(onsets, start, timestamp) + 1; i < onsets.length && onsets[i] < end; i++) {
        candidates.push(onsets[i]);
      }
    }
    const cueObj = {
      shake: shake ? candidates : [],
      // Coalesce dense cues across cuts as well as within a shot. The pulse lasts 0.45s.
      flash: flash ? candidates.filter((onset) => {
        if (onset < lastFlash + 0.5) return false;
        lastFlash = onset;
        return true;
      }) : [],
    };
    if (lightning && thunderOnsets.length) {
      const bolts = [];
      for (let i = Math.max(0, lastAtOrBefore(thunderOnsets, start - 0.2, timestamp) + 1); i < thunderOnsets.length && thunderOnsets[i] < end; i++) {
        const onset = Math.max(start, thunderOnsets[i]);
        if (onset < lastLightning + 0.45) continue;
        lastLightning = onset;
        bolts.push(onset);
      }
      if (bolts.length) cueObj.lightning = bolts;
    }
    return cueObj;
  });
}

export function cueElapsed(cues, time) {
  const index = lastAtOrBefore(cues, time, timestamp);
  return index < 0 ? SETTLED_CUE_SECONDS : time - cues[index];
}

export function lightningCueElapsed(cues, time) {
  if (!cues?.length) return -1;
  const leadTime = time + 0.06;
  const index = lastAtOrBefore(cues, leadTime, timestamp);
  return index < 0 ? 99 : leadTime - cues[index];
}

// Keep each valid region depth paired with its original center. A pull uses
// at most two planes, in the order specified by the shot.
function focusTargets(camLayer) {
  const rawDepths = Array.isArray(camLayer?.focus_depths_m) ? camLayer.focus_depths_m : [];
  const rawCenters = Array.isArray(camLayer?.focus_centers) ? camLayer.focus_centers : [];
  const targets = [];
  for (let i = 0; i < rawDepths.length && targets.length < 2; i++) {
    const v = Number(rawDepths[i]);
    if (!Number.isFinite(v) || v <= 0) continue;
    const c = rawCenters[i];
    targets.push({z: v, uv: Array.isArray(c) && c.length === 2 ? c : null});
  }
  return targets;
}

function focusPlanes(depthMeta, mode, [first, second]) {
  if (second) return [first, second];
  const zP10 = Math.max(0.3, Number(depthMeta.z_p10) || 1.5);
  const zP25 = Math.max(zP10, Number(depthMeta.z_p25) || 2.5);
  const zP50 = Math.max(zP25, Number(depthMeta.z_p50) || 6.0);
  const zP90 = Math.max(zP50, Number(depthMeta.z_p90) || 18.0);
  const subjectZ = Math.max(0.3, Number(depthMeta.subject_z) || zP25);
  const rackStartZ = Math.max(0.3, Number(depthMeta.rack_start_z) || zP90);

  const subject = {z: subjectZ};
  const near = {z: zP10};
  if (first) {
    if (mode === "shallow") return [first, first];
    if (mode === "near_to_far") {
      return first.z > zP10 * 1.25
        ? [near, first]
        : [first, {z: Math.max(zP90, first.z * 2.2)}];
    }
    if (mode === "far_to_near" || mode === "rack_in") {
      return [{z: Math.max(rackStartZ, first.z * 1.8)}, first];
    }
    return [subject, first];
  }

  switch (mode) {
    case "shallow": return [subject, subject];
    case "near_to_far": return [near, {z: subjectZ > zP10 * 1.45 ? Math.max(subjectZ, zP50) : zP90}];
    case "far_to_near": return [{z: Math.max(zP90, subjectZ * 1.6)}, {z: Math.min(subjectZ, zP25)}];
    case "rack_in": return [{z: rackStartZ}, subject];
    default:
      return subjectZ > zP10 * 1.35 ? [near, subject] : [subject, {z: Math.max(zP50, zP90 * 0.72)}];
  }
}

function focusProgress(mode, progress, elapsed) {
  if (mode === "shallow") return 1;
  if (mode === "rack_in") return smootherstep((Math.max(0, Number(elapsed) || 0) - 0.06) / 1.16);
  // Hold the opening frame to 12% and settle on the final plane at 86%.
  return smootherstep((clamp01(progress) - 0.12) / 0.74);
}

/**
 * Resolve optical thin-lens focus depth & coupled 3D parallax pivot for a shot:
 * 1) Explicit camera focus_pull / focus_regions or dolly_focus preset (diopter-linear pull + pivot UV tracking)
 * 2) Automatic dialogue speaker-turn focus_cues
 */
export function resolveShotFocusDepthMeta(depthMeta, layers, focusCues, progress, elapsed, effects = null) {
  if (!depthMeta) return depthMeta;
  const camLayer = Array.isArray(layers)
    ? layers.find((layer) => layer && (layer.focus_pull || layer.focus_regions?.length || layer.preset === "dolly_focus"))
    : null;
  const hasDollyFocus = Boolean(camLayer?.preset === "dolly_focus" || effects?.includes?.("dolly_focus"));
  if (!camLayer && !hasDollyFocus) return resolveFocusDepthMeta(depthMeta, focusCues, elapsed);
  const targets = focusTargets(camLayer);
  let mode = camLayer?.focus_pull;
  if (!mode && (hasDollyFocus || targets.length === 2)) mode = "subject_shift";
  if (!mode && targets.length === 1) mode = "shallow";
  if (!mode) return resolveFocusDepthMeta(depthMeta, focusCues, elapsed);

  const [start, end] = focusPlanes(depthMeta, mode, targets);
  const mixAmt = focusProgress(mode, progress, elapsed);
  const focusZ = diopterLerp(start.z, end.z, mixAmt);
  const nextMeta = { ...depthMeta, focus_z: focusZ, explicit_focus_pull: true };
  const baseUv = Array.isArray(depthMeta.subject_uv) && depthMeta.subject_uv.length === 2
    ? depthMeta.subject_uv
    : [0.5, 0.46];
  if (start.uv || end.uv) {
    const a = start.uv || baseUv;
    const b = end.uv || baseUv;
    nextMeta.focus_uv = [
      round6(a[0] + (b[0] - a[0]) * mixAmt),
      round6(a[1] + (b[1] - a[1]) * mixAmt),
    ];
    // A rack changes the lens only. Dolly tracking and fixed subject locks
    // still steer framing, including the existing single-region presets.
    if (hasDollyFocus || mode === "shallow") nextMeta.subject_uv = nextMeta.focus_uv;
  }
  return nextMeta;
}

// Timeline cue arrays are immutable shot inputs. Bake interrupted pulls once
// so seeking, reverse scrubbing and sequential export use identical endpoints.
const focusTracks = new WeakMap();
function focusStarts(cues, subjectZ) {
  const cached = focusTracks.get(cues);
  if (cached?.subjectZ === subjectZ && cached.starts.length === cues.length) return cached.starts;
  const starts = [cues[0].z ?? subjectZ];
  for (let i = 1; i < cues.length; i++) {
    const prev = cues[i - 1];
    const progress = smootherstep((cues[i].time - prev.time) / FOCUS_PULL_SECONDS);
    starts.push(diopterLerp(starts[i - 1], prev.z ?? subjectZ, progress));
  }
  focusTracks.set(cues, {subjectZ, starts});
  return starts;
}

export function resolveFocusDepthMeta(depthMeta, focusCues, elapsed) {
  if (!depthMeta || !Array.isArray(focusCues) || focusCues.length < 2) return depthMeta;
  const t = Math.max(0, Number(elapsed) || 0);
  const idx = lastAtOrBefore(focusCues, t, cueTimeOf);
  if (idx <= 0) {
    const first = focusCues[0];
    return {
      ...depthMeta,
      focus_z: first.z ?? depthMeta.subject_z,
    };
  }
  const subjectZ = depthMeta.subject_z ?? 4;
  const starts = focusStarts(focusCues, subjectZ);
  const curr = focusCues[idx];
  const p = smootherstep((t - curr.time) / FOCUS_PULL_SECONDS);
  const z = diopterLerp(starts[idx], curr.z ?? subjectZ, p);
  return { ...depthMeta, focus_z: z };
}

function sizeCanvas(canvas, w, h) {
  if (canvas.width !== w || canvas.height !== h) {
    canvas.width = w;
    canvas.height = h;
  }
}

const emptyEffects = {atmospheres: [], lights: []};
const effectLayers = new WeakMap();
function splitEffects(list) {
  if (!Array.isArray(list) || !list.length) return emptyEffects;
  const cached = effectLayers.get(list);
  if (cached) return cached;
  const atmospheres = [];
  const lights = [];
  for (const id of list) {
    if (atmosphereEffects.has(id)) atmospheres.push(id);
    else if (lightEffects.has(id)) lights.push(id);
  }
  const layers = {atmospheres, lights};
  effectLayers.set(list, layers);
  return layers;
}

function isSingleLayerPair(atmospheres, lights, atmoId, lightId) {
  return atmospheres.length <= 1 && lights.length <= 1 &&
    (!atmospheres.length || Boolean(atmoId)) && (!lights.length || Boolean(lightId));
}

export function clearEffectPreview(canvas) {
  if (!canvas) return;
  if (lastPaintArgs?.[0] === canvas) lastPaintArgs = null;
  destroyWebGPUCanvas(canvas);
}

// Preview canvases stay independent of the player's clock; shot previews can opt into WebGPU + Depth Pro 2.
export function paintEffectPreview(canvas, image, effects, seconds, duration, options = null) {
  const {atmospheres, lights} = splitEffects(effects);
  const camera = cameraFrame(effects, seconds / duration, seconds);
  image.style.transform = camera.css;
  image.style.filter = camera.filter;
  if (options?.useWebGPU) {
    const atmoId = ATMO_IDS[atmospheres[0]] || 0;
    const lightId = LIGHT_IDS[lights[0]] || 0;
    const depthImage = readyDepthImage(options.depthUrl);
    const normalImage = readyNormalImage(options.normalUrl);
    const pointer = options.pointer || null;
    const explicit3d = Boolean(effects?.includes?.("look_3d") || effects?.includes?.("dolly_focus"));
    const hasDepthCam = Boolean(
      depthImage && (options.depthMeta?.depth_strength ?? 1) > 0.01 &&
      (camMoves(camera, effects) || pointerEngaged(pointer) || options.focusZ > 0)
    );
    if ((atmoId || lightId || hasDepthCam) && isSingleLayerPair(atmospheres, lights, atmoId, lightId)) {
      if (gpuStatus() === "idle") probeWebGPU(options.onReady);
      const w = Math.max(1, Math.round(canvas.clientWidth || canvas.width || 640));
      const h = Math.max(1, Math.round(canvas.clientHeight || canvas.height || 360));
      const t = Math.max(0, seconds);
      const progress = clamp01(seconds / Math.max(0.001, duration));
      let resolvedDepthMeta = options.depthMeta
        ? resolveShotFocusDepthMeta(options.depthMeta, null, null, progress, t, effects)
        : null;
      if (resolvedDepthMeta && options.focusZ > 0) {
        resolvedDepthMeta = { ...resolvedDepthMeta, focus_z: options.focusZ };
      }
      if (resolvedDepthMeta && options.parallax === false && !explicit3d) {
        resolvedDepthMeta = { ...resolvedDepthMeta, parallax_scale: 0 };
      }
      if (renderWebGPU(canvas, atmoId, lightId, t, w, h, {
        stillBack: image,
        cam: camera,
        shotIndex: options.shotIndex ?? 0,
        cueElapsed: t,
        depthImage,
        depthMeta: resolvedDepthMeta,
        normalImage,
        regionAssets: attachRegionAssets(options.regions),
        rackActive: Boolean(effects?.includes?.("rack_focus") || effects?.includes?.("dolly_focus")),
        pointer,
        progress,
      })) {
        return;
      }
    }
    clearWebGPU(canvas);
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const {width, height} = canvas;
  ctx.clearRect(0, 0, width, height);
  paintLayer2D(ctx, atmospheres, lights, seconds, seconds, width, height, 0, camera);
}

let lastPaintArgs = null;
const repaintLast = () => { if (lastPaintArgs?.[0]?.isConnected) paintEffects(...lastPaintArgs); };
const paintedOverlays = new WeakSet();
const dissolveCanvases = new WeakMap();
const maskImages = new Map();
const depthImages = new Map();
const normalImages = new Map();
const backgroundImages = new Map();
const layerImages = new Map();
const stackBuffers = new WeakMap();

const layerMaskUrls = (layer) => layer.mask_urls?.length ? layer.mask_urls : (layer.mask_url ? [layer.mask_url] : []);

const readyPoolImage = (pool, url) => {
  const image = url ? pool.get(url)?.image : null;
  return image?.complete && image.naturalWidth > 0 ? image : null;
};
const readyDepthImage = (url) => readyPoolImage(depthImages, url);
const readyNormalImage = (url) => readyPoolImage(normalImages, url);
const readyBackgroundImage = (url) => readyPoolImage(backgroundImages, url);
const readyLayerImage = (url) => readyPoolImage(layerImages, url);

function resolveReadyDepthLayers(dl) {
  if (!dl || !dl.depth_url || !Array.isArray(dl.layers) || dl.layers.length < 2) return null;
  const depthImg = readyLayerImage(dl.depth_url);
  if (!depthImg) return null;
  const layers = [];
  for (let i = 0; i < Math.min(3, dl.layers.length); i++) {
    const entry = dl.layers[i];
    const img = readyLayerImage(entry?.url);
    if (!img) return null;
    layers.push({
      img,
      src: img.currentSrc || img.src,
      dMin: Number(entry?.d_min ?? 0),
      dMax: Number(entry?.d_max ?? 1),
      dMed: Number(entry?.d_med ?? 0.5),
    });
  }
  return {
    depthImg,
    depthSrc: depthImg.currentSrc || depthImg.src,
    layers,
    key: `${depthImg.currentSrc || depthImg.src}|${layers.map((l) => l.src).join("|")}`,
  };
}

const MAX_CACHED_IMAGES = 48;
const layerAssetMemo = new WeakMap();
const regionAssetMemo = new WeakMap();
let maskPoolVersion = 0;

function preloadImagePool(pool, urls, { swallowErrors = false } = {}) {
  const isMaskPool = pool === maskImages;
  const ready = [...new Set(urls.filter(Boolean))].map((url) => {
    let entry = pool.get(url);
    if (entry) {
      pool.delete(url);
    } else {
      const image = new Image();
      image.src = url;
      const decoded = image.decode();
      if (isMaskPool) {
        maskPoolVersion++;
        decoded.then(() => { maskPoolVersion++; }, () => {});
      }
      entry = { image, ready: swallowErrors ? decoded.catch(() => null) : decoded };
    }
    pool.set(url, entry);
    return entry.ready;
  });
  // The player can seek across a long project without holding all decoded assets.
  while (pool.size > MAX_CACHED_IMAGES) {
    pool.delete(pool.keys().next().value);
    if (isMaskPool) maskPoolVersion++;
  }
  return Promise.all(ready);
}

const attachLayerAssets = (items) => {
  if (!Array.isArray(items) || !items.length) return [];
  const cached = layerAssetMemo.get(items);
  if (cached && cached.version === maskPoolVersion && cached.allReady) return cached.result;
  let allReady = true;
  const result = items.map((layer) => {
    const maskUrls = layerMaskUrls(layer);
    const imgs = maskUrls.map((url) => maskImages.get(url)?.image).filter((img) => img?.naturalWidth);
    if (imgs.length !== maskUrls.length) allReady = false;
    return { ...layer, maskUrls, maskImages: imgs };
  });
  layerAssetMemo.set(items, { version: maskPoolVersion, allReady, result });
  return result;
};

const attachRegionAssets = (regions) => {
  if (!Array.isArray(regions) || !regions.length) return null;
  const cached = regionAssetMemo.get(regions);
  if (cached && cached.version === maskPoolVersion && cached.allReady) return cached.result;
  let allReady = true;
  const attached = [];
  for (const region of regions) {
    const img = readyPoolImage(maskImages, region?.url);
    if (img) attached.push({ ...region, maskImage: img });
    else if (region?.url) allReady = false;
  }
  const result = attached.length ? attached : null;
  regionAssetMemo.set(regions, { version: maskPoolVersion, allReady, result });
  return result;
};

export function getCachedDepthImage(url) {
  return readyDepthImage(url);
}

export function getCachedMaskImage(url) {
  return readyPoolImage(maskImages, url);
}

export function preloadRegionMasks(regions) {
  return preloadImagePool(maskImages, (regions || []).map((region) => region?.url), { swallowErrors: true });
}

export function preloadEffectDepths(shots) {
  return preloadImagePool(depthImages, (shots || []).map((shot) => shot?.depth_url), { swallowErrors: true });
}

export function preloadEffectNormals(shots) {
  return preloadImagePool(normalImages, (shots || []).map((shot) => shot?.normal_url), { swallowErrors: true });
}

export function preloadEffectBackgrounds(shots) {
  return preloadImagePool(backgroundImages, (shots || []).map((shot) => shot?.background_url), { swallowErrors: true });
}

export function preloadEffectLayers(shots) {
  const urls = (shots || []).flatMap((shot) => {
    const dl = shot?.depth_layers;
    if (!dl || !Array.isArray(dl.layers)) return [];
    return [dl.depth_url, ...dl.layers.map((l) => l?.url)].filter(Boolean);
  });
  return preloadImagePool(layerImages, urls, { swallowErrors: true });
}

export function preloadEffectMasks(shots) {
  return preloadImagePool(maskImages, (shots || []).flatMap((shot) => (shot?.effect_layers || []).flatMap(layerMaskUrls)), { swallowErrors: true });
}

export function warmUpcomingShot(hostDoc, shot) {
  if (!hostDoc || !shot?.effect_layers?.length) return false;
  return warmWebGPUAssets(hostDoc, attachLayerAssets(shot.effect_layers));
}

const DEPTH_PALETTE = [
  [13, 8, 41],
  [92, 26, 122],
  [184, 55, 90],
  [240, 124, 46],
  [252, 242, 156],
];

let depthVisLut = null;
function getDepthVisLut() {
  if (depthVisLut) return depthVisLut;
  const lut = new Uint8Array(1024 * 3);
  const maxIdx = DEPTH_PALETTE.length - 1;
  for (let step = 0; step < 1024; step++) {
    const u = step / 1023;
    const t = Math.pow(u, 0.7) * maxIdx;
    const lo = Math.min(maxIdx - 1, Math.floor(t));
    const f = t - lo;
    const a = DEPTH_PALETTE[lo];
    const b = DEPTH_PALETTE[lo + 1];
    const base = step * 3;
    lut[base] = Math.round(a[0] + (b[0] - a[0]) * f);
    lut[base + 1] = Math.round(a[1] + (b[1] - a[1]) * f);
    lut[base + 2] = Math.round(a[2] + (b[2] - a[2]) * f);
  }
  depthVisLut = lut;
  return lut;
}

/** Convert RG8-encoded inverse-depth RGBA pixels in-place into a readable near-bright false-color map. */
export function colorizeDepthRgba(data) {
  const lut = getDepthVisLut();
  for (let i = 0; i < data.length; i += 4) {
    const base = (((data[i] << 8) | data[i + 1]) >> 6) * 3;
    data[i] = lut[base];
    data[i + 1] = lut[base + 1];
    data[i + 2] = lut[base + 2];
    data[i + 3] = 255;
  }
  return data;
}

/** Decode and paint a shot's RG8 depth PNG onto ``canvas`` as a false-color depth overlay. */
export async function paintDepthVisualization(canvas, depthUrl) {
  if (!canvas || !depthUrl) return false;
  await preloadEffectDepths([{ depth_url: depthUrl }]);
  const img = depthImages.get(depthUrl)?.image;
  if (!img?.naturalWidth || !img?.naturalHeight) return false;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext?.("2d", { willReadFrequently: true });
  if (!ctx) return false;
  ctx.drawImage(img, 0, 0);
  const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
  colorizeDepthRgba(frame.data);
  ctx.putImageData(frame, 0, 0);
  return true;
}

/** Convert OpenCV hemisphere RGBA normal pixels (nx*0.5+0.5, ny*0.5+0.5, -nz, validA) in-place to standard (+X right, +Y up, +Z camera) normal map colors. */
export function colorizeNormalRgba(data) {
  for (let i = 0; i < data.length; i += 4) {
    if (data[i + 3] === 0) continue;
    data[i + 1] = 255 - data[i + 1];
    data[i + 2] = Math.min(255, 128 + ((data[i + 2] + 1) >> 1));
  }
  return data;
}

/** Paint a shot's view-space RGBA8 normal PNG onto ``canvas`` as an inspectable normal-map overlay. */
export async function paintNormalVisualization(canvas, normalUrl) {
  if (!canvas || !normalUrl) return false;
  await preloadEffectNormals([{ normal_url: normalUrl }]);
  const img = normalImages.get(normalUrl)?.image;
  if (!img?.naturalWidth || !img?.naturalHeight) return false;
  canvas.width = img.naturalWidth;
  canvas.height = img.naturalHeight;
  const ctx = canvas.getContext?.("2d");
  if (!ctx) return false;
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0);
  if (ctx.getImageData && ctx.putImageData) {
    const frame = ctx.getImageData(0, 0, canvas.width, canvas.height);
    colorizeNormalRgba(frame.data);
    ctx.putImageData(frame, 0, 0);
  }
  return true;
}

function drawInShot(ctx, image, cam, w, h) {
  const scale = Math.min(w / image.naturalWidth, h / image.naturalHeight);
  const width = image.naturalWidth * scale;
  const height = image.naturalHeight * scale;
  ctx.translate(w * (0.5 + cam.tx / 100), h * (0.5 + cam.ty / 100));
  ctx.rotate(cam.angle * Math.PI / 180);
  ctx.scale(cam.scale, cam.scale);
  ctx.drawImage(image, -width / 2, -height / 2, width, height);
}

const fullFrameMemo = new WeakMap();
const EMPTY_FULL_FRAME = Object.freeze([]);
function fullFrame(presets) {
  if (!Array.isArray(presets) || !presets.length) return EMPTY_FULL_FRAME;
  const cached = fullFrameMemo.get(presets);
  if (cached && cached.length === presets.length) {
    let same = true;
    for (let i = 0; i < presets.length; i++) {
      if (cached[i].preset !== presets[i]) {
        same = false;
        break;
      }
    }
    if (same) return cached;
  }
  const built = presets.map((preset) => ({ preset, mode: "full_frame" }));
  fullFrameMemo.set(presets, built);
  return built;
}

function paintShotStack(target, scratch, matte, image, layers, seconds, cue, seed, cam, lightCue = -1) {
  const {width: w, height: h} = target.canvas;
  target.fillStyle = "#000";
  target.fillRect(0, 0, w, h);
  if (!image?.naturalWidth) return;
  target.save();
  if (cam.blur) target.filter = `blur(${cam.blur * 4.5}px)`;
  drawInShot(target, image, cam, w, h);
  target.restore();
  for (const layer of layers) {
    const {preset, mode} = layer;
    const atmosphere = atmosphereEffects.has(preset);
    if (!atmosphere && !lightEffects.has(preset)) continue;
    const masks = layer.maskImages;
    if (mode !== "full_frame" && (!masks.length || masks.length !== layer.maskUrls.length)) continue;
    scratch.clearRect(0, 0, w, h);
    paintLayer2D(scratch, atmosphere ? [preset] : [], atmosphere ? [] : [preset], seconds, cue, w, h, seed, cam, lightCue, layer, target.canvas);
    if (mode !== "full_frame" && masks.length) {
      scratch.save();
      scratch.globalCompositeOperation = mode === "inside" ? "destination-in" : "destination-out";
      const feather = layer.feather ?? 1;
      if (feather) scratch.filter = `blur(${feather * Math.max(w, h) / 1280}px)`;
      // Draw through a full-frame matte so destination-in also clears outside the image rectangle.
      sizeCanvas(matte.canvas, w, h);
      matte.clearRect(0, 0, w, h);
      for (const mask of masks) {
        matte.save();
        drawInShot(matte, mask, cam, w, h);
        matte.restore();
      }
      scratch.drawImage(matte.canvas, 0, 0);
      scratch.restore();
    }
    target.save();
    target.globalAlpha = layer.intensity ?? 1;
    target.drawImage(scratch.canvas, 0, 0);
    target.restore();
  }
}

function paintEnhancedScene(canvas, scene, t, width, height) {
  clearWebGPU(canvas);
  const ctx = canvas.getContext("2d");
  if (!ctx) return false;
  const {layers, backLayers, fading, cueElapsed: cue} = scene;
  const scale = Math.min(1, 1280 / Math.max(width, height));
  const w = Math.max(1, Math.round(width * scale)), h = Math.max(1, Math.round(height * scale));
  if (!stackBuffers.has(canvas)) {
    stackBuffers.set(canvas, Array.from({length: 3}, () => canvas.ownerDocument.createElement("canvas").getContext("2d")));
  }
  const [front, layer, matte] = stackBuffers.get(canvas);
  sizeCanvas(canvas, w, h);
  sizeCanvas(layer.canvas, w, h);
  const lightCue = scene?.lightningCueElapsed ?? -1;
  const backLightCue = scene?.backLightningCueElapsed ?? -1;
  paintShotStack(ctx, layer, matte, scene.stillBack, fading ? backLayers : layers,
    fading ? scene.backElapsed : t, fading ? scene.backCueElapsed : cue,
    fading ? scene.backShotIndex : scene.shotIndex, fading ? scene.backCam : scene.cam,
    fading ? backLightCue : lightCue);
  if (fading) {
    sizeCanvas(front.canvas, w, h);
    sizeCanvas(matte.canvas, w, h);
    paintShotStack(front, layer, matte, scene.stillFront, layers,
      t, cue, scene.shotIndex, scene.cam, lightCue);
    paintTransition2D(ctx, front.canvas, scene.fadeMix, scene.transition || "dissolve", scene.shotIndex ?? 1, w, h, matte);
  }
  return true;
}

export function paintEffects(canvas, effects, seconds, showBackend, scene = null) {
  const fading = Boolean(scene?.fading && (scene?.fadeMix ?? 1) < 1);
  // Camera-only frames use the still's CSS transform. Avoid forcing layout after
  // every transform change when there is no canvas pass to size.
  const layered = scene?.layers || (fading && scene?.backLayers);
  const { atmospheres, lights } = splitEffects(effects);
  const { atmospheres: backAtmospheres, lights: backLights } = splitEffects(fading ? scene?.backEffects : null);
  const t = Math.max(0, seconds);
  const cueT = Math.max(0, scene?.cueElapsed ?? t);
  const depthImage = readyDepthImage(scene?.depthUrl);
  const backDepthImage = fading ? readyDepthImage(scene?.backDepthUrl) : null;
  const normalImage = readyNormalImage(scene?.normalUrl);
  const backNormalImage = fading ? readyNormalImage(scene?.backNormalUrl) : null;
  const depthLayers = resolveReadyDepthLayers(scene?.depthLayers);
  const backDepthLayers = fading ? resolveReadyDepthLayers(scene?.backDepthLayers) : null;
  // Keep Moebius plates optional/off by default; never bind when clean depth layers are active.
  const plateImage = (!depthLayers && scene?.backgroundEnabled === true)
    ? (readyBackgroundImage(scene?.backgroundUrl) || scene?.plateImage || null)
    : null;
  const backPlateImage = (fading && !backDepthLayers && scene?.backBackgroundEnabled === true)
    ? (readyBackgroundImage(scene?.backBackgroundUrl) || scene?.backPlateImage || null)
    : null;

  const ptrActive = pointerEngaged(scene?.pointer);
  const transition = scene?.transition || "dissolve";
  const hasOpticalTransition = Boolean(fading && transition !== "dissolve" && transition !== "cut");
  const hasDepthCam = Boolean(
    scene?.layerDiagnostic ||
    (depthImage && (scene?.depthMeta?.depth_strength ?? 1) > 0.01 && (scene?.depthMeta?.focus_z || ptrActive || camMoves(scene?.cam, effects))) ||
    (fading && backDepthImage && (scene?.backDepthMeta?.depth_strength ?? 1) > 0.01 && (scene?.backDepthMeta?.focus_z || ptrActive || camMoves(scene?.backCam, scene?.backEffects))) ||
    (scene?.pointer && (scene.pointer.active ?? 0) > 0.01 && scene.pointer.mode === 1)
  );

  const exportBlur = scene?.exportSize && (scene.cam?.blur || (fading && scene.backCam?.blur));
  if (!exportBlur && !layered && !atmospheres.length && !lights.length && !backAtmospheres.length && !backLights.length && !hasDepthCam && !hasOpticalTransition) {
    if (scene?.exportSize) {
      showBackend?.(null);
      return;
    }
    lastPaintArgs = null;
    if (paintedOverlays.delete(canvas)) {
      clearWebGPU(canvas);
      canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    }
    showBackend?.(null);
    return;
  }
  const width = scene?.exportSize?.width ?? scene?.stageSize?.width ?? Math.max(1, Math.round(canvas.clientWidth));
  const height = scene?.exportSize?.height ?? scene?.stageSize?.height ?? Math.max(1, Math.round(canvas.clientHeight));
  const exportMode = Boolean(scene?.exportSize || scene?.stageSize);
  if (layered || scene?.exportSize) {
    paintedOverlays.add(canvas);
    if (!exportMode) {
      lastPaintArgs = [canvas, effects, seconds, showBackend, scene];
      if (gpuStatus() !== "unavailable") probeWebGPU(repaintLast, { layers: true });
    }
    const layerScene = {
      ...scene,
      exportMode,
      fading,
      cueElapsed: cueT,
      depthImage,
      backDepthImage,
      normalImage,
      backNormalImage,
      depthLayers,
      backDepthLayers,
      plateImage,
      backPlateImage,
      regionAssets: attachRegionAssets(scene?.regions),
      backRegionAssets: fading ? attachRegionAssets(scene?.backRegions) : null,
      layers: attachLayerAssets(scene?.layers ?? fullFrame(effects)),
      backLayers: fading ? attachLayerAssets(scene?.backLayers ?? fullFrame(scene?.backEffects)) : null,
    };
    if (renderWebGPULayers(canvas, layerScene.layers, t, width, height, layerScene)) {
      showBackend?.("WebGPU");
      return;
    }
    if (scene.exportSize) throw new Error("WebGPU could not render shot " + (scene.shotIndex + 1) + ".");
    const painted = paintEnhancedScene(canvas, layerScene, t, width, height);
    showBackend?.(painted ? "Canvas 2D" : "Unavailable");
    return;
  }

  paintedOverlays.add(canvas);
  if (!exportMode) {
    lastPaintArgs = [canvas, effects, seconds, showBackend, scene];
    if (gpuStatus() !== "unavailable") {
      probeWebGPU(repaintLast, { layers: Boolean(scene?.stillBack) });
    }
  }
  const atmoId = ATMO_IDS[atmospheres[0]] || 0;
  const lightId = LIGHT_IDS[lights[0]] || 0;
  const backAtmoId = ATMO_IDS[backAtmospheres[0]] || 0;
  const backLightId = LIGHT_IDS[backLights[0]] || 0;
  const gpuScene = scene ? {
    ...scene,
    exportMode,
    fading,
    cueElapsed: cueT,
    backAtmoId,
    backLightId,
    depthImage,
    backDepthImage,
    normalImage,
    backNormalImage,
    depthLayers,
    backDepthLayers,
    plateImage,
    backPlateImage,
    regionAssets: attachRegionAssets(scene?.regions),
    backRegionAssets: fading ? attachRegionAssets(scene?.backRegions) : null,
    rackActive: Boolean(!scene.focusOff && (effects?.includes?.("rack_focus") || effects?.includes?.("dolly_focus"))),
    backRackActive: Boolean(!scene.focusOff && fading && (scene.backEffects?.includes?.("rack_focus") || scene.backEffects?.includes?.("dolly_focus"))),
  } : null;
  if (
    isSingleLayerPair(atmospheres, lights, atmoId, lightId) &&
    isSingleLayerPair(backAtmospheres, backLights, backAtmoId, backLightId) &&
    renderWebGPU(canvas, atmoId, lightId, t, width, height, gpuScene)
  ) {
    showBackend?.("WebGPU");
    return;
  }
  if (hasOpticalTransition && scene?.stillBack?.naturalWidth && scene?.stillFront?.naturalWidth) {
    const transScene = {
      ...scene,
      fading,
      cueElapsed: cueT,
      layers: attachLayerAssets(fullFrame(effects)),
      backLayers: attachLayerAssets(fullFrame(scene?.backEffects)),
    };
    const painted = paintEnhancedScene(canvas, transScene, t, width, height);
    showBackend?.(painted ? "Canvas 2D" : "Unavailable");
    return;
  }
  clearWebGPU(canvas);
  if (!atmospheres.length && !lights.length && !backAtmospheres.length && !backLights.length) {
    if (paintedOverlays.delete(canvas)) {
      canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
    }
    showBackend?.(null);
    return;
  }
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    showBackend?.("Unavailable");
    return;
  }
  const scale = Math.min(1, 960 / Math.max(width, height));
  const w = Math.max(1, Math.round(width * scale)), h = Math.max(1, Math.round(height * scale));
  sizeCanvas(canvas, w, h);
  ctx.clearRect(0, 0, w, h);

  const shotSeed = scene?.shotIndex ?? 0;
  const cam = scene?.cam || null;
  const lightCueT = scene?.lightningCueElapsed ?? -1;
  if (fading) {
    let buffer = dissolveCanvases.get(canvas);
    if (!buffer) {
      buffer = canvas.ownerDocument.createElement("canvas");
      dissolveCanvases.set(canvas, buffer);
    }
    sizeCanvas(buffer, w, h);
    const layer = buffer.getContext("2d");
    const fadeMix = clamp01(scene.fadeMix ?? 1);
    const backT = Math.max(0, scene.backElapsed ?? 0);
    const backCueT = Math.max(0, scene.backCueElapsed ?? backT);
    const backLightCueT = scene.backLightningCueElapsed ?? -1;
    // Add the weighted premultiplied layers so identical effects retain their opacity.
    withComposite(ctx, "lighter", () => {
      blendLayer2D(ctx, layer, backAtmospheres, backLights, backT, backCueT, 1 - fadeMix,
        scene.backShotIndex ?? 0, scene.backCam, backLightCueT);
      blendLayer2D(ctx, layer, atmospheres, lights, t, cueT, fadeMix, shotSeed, cam, lightCueT);
    });
  } else {
    paintLayer2D(ctx, atmospheres, lights, t, cueT, w, h, shotSeed, cam, lightCueT);
  }
  showBackend?.("Canvas 2D");
}

// Plain stills and CSS moves need no HDR, depth or layer pipelines.
export function needsStageEffects(shots, enabled = true) {
  return shots.some(shot => {
    if (shot.depth_url || (shot.fade && shot.transition && !["cut", "dissolve"].includes(shot.transition))) return true;
    if (!enabled) return false;
    if (shot.effect_layers || shot.effects?.includes("rack_focus")) return true;
    const {atmospheres, lights} = splitEffects(shot.effects);
    return Boolean(atmospheres.length || lights.length);
  });
}

export function prepareStageEffects(shots, enabled = true, onReady = undefined) {
  return needsStageEffects(shots, enabled) && probeWebGPU(onReady, {layers: true});
}

/** Preload all effect masks, SAM region masks, depth maps, and normal maps for a list of shots in parallel. */
export function preloadShotAssets(shots) {
  const list = (shots || []).filter(Boolean);
  if (!list.length) return Promise.resolve();
  const tasks = [];
  if (list.some(s => s.effect_layers?.some(l => l.mask_url || l.mask_urls?.length))) tasks.push(preloadEffectMasks(list));
  const regions = list.flatMap(s => s.regions || []);
  if (regions.length) tasks.push(preloadRegionMasks(regions));
  if (list.some(s => s.depth_url)) tasks.push(preloadEffectDepths(list));
  if (list.some(s => s.normal_url)) tasks.push(preloadEffectNormals(list));
  if (list.some(s => s.depth_layers?.depth_url)) tasks.push(preloadEffectLayers(list));
  if (list.some(s => !s.depth_layers && s.background_enabled === true && s.background_url)) tasks.push(preloadEffectBackgrounds(list));
  return tasks.length ? Promise.all(tasks) : Promise.resolve();
}
