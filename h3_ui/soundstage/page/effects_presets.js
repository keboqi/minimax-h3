// Pure preset catalogs, math helpers, color parsing, 3D light track evaluation,
// and bloom/emitter classification shared across WebGPU, Canvas 2D, and stage modules.

export const clamp01 = (value) => Math.max(0, Math.min(1, value));
export const round3 = (value) => (Math.round(value * 1000) / 1000) || 0;
// Sub-micron float precision for GPU camera/focus uniforms eliminates 1e-3 scale/focus quantization ticks at 60fps.
export const round6 = (value) => (Math.round(value * 1000000) / 1000000) || 0;

// C2-continuous quintic smootherstep (zero velocity kink AND zero acceleration jerk at both endpoints).
export function smootherstep(p) {
  const u = clamp01(p);
  return u * u * u * (u * (u * 6 - 15) + 10);
}

export function diopterLerp(zA, zB, mixAmt) {
  const m = clamp01(mixAmt);
  if (m <= 0) return round6(zA);
  if (m >= 1) return round6(zB);
  const invA = 1 / Math.max(0.2, zA);
  const invB = 1 / Math.max(0.2, zB);
  return round6(1 / Math.max(1e-4, invA + (invB - invA) * m));
}

export const ATMO_IDS = {
  rain: 1, snow: 2, fog: 3, dust: 4, embers: 5, sunbeams: 6, smoke: 7, petals: 8,
  underwater: 9, fireflies: 10, water_reflection: 11, heat_haze: 12,
};

export const LIGHT_IDS = {
  lightning: 1, flash: 2, warm_glow: 3, cold_tint: 4, flicker: 5,
  vignette: 6, film_grain: 7, dream_bloom: 8, scanlines: 9, spotlight: 10,
  light_3d: 11, env_light: 12, memory_grade: 13,
};

export const TRANSITION_MODE_IDS = {
  cut: 0,
  dissolve: 0,
  depth_dissolve: 1,
  rack_dissolve: 2,
  whip_pan: 3,
};

export const LIGHT_COLOR_RGB = {
  warm: [1.0, 0.75, 0.45],
  amber: [1.0, 0.66, 0.30],
  gold: [1.0, 0.89, 0.60],
  white: [0.96, 0.97, 1.0],
  daylight: [1.0, 0.96, 0.90],
  golden_hour: [1.0, 0.68, 0.36],
  dawn: [1.0, 0.75, 0.64],
  dusk: [0.48, 0.53, 0.85],
  night: [0.30, 0.45, 0.72],
  overcast: [0.72, 0.78, 0.86],
  cool: [0.56, 0.75, 1.0],
  moonlight: [0.58, 0.75, 1.0],
  cyan: [0.36, 0.88, 1.0],
  fire: [1.0, 0.48, 0.21],
  crimson: [1.0, 0.30, 0.30],
  emerald: [0.29, 0.91, 0.69],
  violet: [0.77, 0.55, 1.0],
};

export const LIGHT_LEVEL_IDS = {
  balanced: 0,
  subtle: 1,
  dramatic: 2,
  bright: 3,
};

export const LIGHT_MOTION_IDS = {
  steady: 0,
  breathe: 1,
  flicker: 2,
  sweep: 3,
  orbit: 4,
  swell: 5,
  fade: 6,
  pulse: 7,
  storm: 8,
  clouds: 9,
  day_to_night: 10,
  night_to_day: 11,
};

export const LIGHT_TYPE_IDS = Object.freeze({
  point: 1,
  spot: 2,
  area: 3,
  directional: 4,
  indoor: 5,
  outdoor: 6,
});

export const MASK_MODE_IDS = { full_frame: 0, inside: 1, outside: 2, behind: 3, emit: 4 };

export const ATMO_NAME_BY_ID = Object.fromEntries(Object.entries(ATMO_IDS).map(([k, v]) => [v, k]));
export const LIGHT_NAME_BY_ID = Object.fromEntries(Object.entries(LIGHT_IDS).map(([k, v]) => [v, k]));
export const IMAGE_ATMOSPHERE = new Set(
  ["rain", "fog", "embers", "sunbeams", "smoke", "underwater", "water_reflection", "heat_haze"].map((id) => ATMO_IDS[id])
);
export const IMAGE_LIGHT = new Set(Object.values(LIGHT_IDS).filter((id) => id !== LIGHT_IDS.vignette));
export const EMITTER_LIGHT_IDS = new Set([
  LIGHT_IDS.light_3d, LIGHT_IDS.warm_glow, LIGHT_IDS.flicker,
  LIGHT_IDS.spotlight, LIGHT_IDS.env_light, LIGHT_IDS.cold_tint, LIGHT_IDS.lightning,
]);
export const LEGACY_INSIDE_EMITTER_IDS = new Set([LIGHT_IDS.light_3d, LIGHT_IDS.warm_glow, LIGHT_IDS.flicker]);

export const TEMPORAL_ATMO_IDS = new Set([ATMO_IDS.fog, ATMO_IDS.smoke, ATMO_IDS.sunbeams]);
export const TEMPORAL_BLOCKED_LIGHT_IDS = new Set([
  LIGHT_IDS.flash, LIGHT_IDS.lightning, LIGHT_IDS.flicker, LIGHT_IDS.film_grain, LIGHT_IDS.scanlines,
]);

export const AIR_TINT = {
  [LIGHT_IDS.lightning]: [0.86, 0.93, 1],
  [LIGHT_IDS.flash]: [0.96, 0.97, 1],
  [LIGHT_IDS.warm_glow]: [1, 0.76, 0.44],
  [LIGHT_IDS.flicker]: [1, 0.62, 0.26],
  [LIGHT_IDS.spotlight]: [1, 0.94, 0.76],
  [LIGHT_IDS.light_3d]: [1, 0.90, 0.68],
  [LIGHT_IDS.env_light]: [1, 0.96, 0.90],
};

const parsedHexCache = new Map();

export function parseLightColor(value) {
  if (typeof value !== "string" || !value) return null;
  const trimmed = value.trim();
  if (!trimmed) return null;
  const key = trimmed.toLowerCase();
  if (Object.hasOwn(LIGHT_COLOR_RGB, key)) return LIGHT_COLOR_RGB[key];
  const cached = parsedHexCache.get(key);
  if (cached !== undefined) return cached;
  if (/^#[0-9a-f]{6}$/.test(key)) {
    const rgb = [
      parseInt(key.slice(1, 3), 16) / 255,
      parseInt(key.slice(3, 5), 16) / 255,
      parseInt(key.slice(5, 7), 16) / 255,
    ];
    if (parsedHexCache.size < 64) parsedHexCache.set(key, rgb);
    return rgb;
  }
  return null;
}

export function parallaxMotionActive(cam, pointer) {
  return Boolean(
    (cam && (
      Math.abs(cam.tx || 0) > 0.001 ||
      Math.abs(cam.ty || 0) > 0.001 ||
      Math.abs((cam.scale ?? 1) - 1) > 0.001 ||
      Math.abs(cam.orbitX || 0) > 0.002 ||
      Math.abs(cam.orbitY || 0) > 0.002
    )) ||
    (pointer && (
      Math.abs(pointer.parallaxX || 0) > 0.002 ||
      Math.abs(pointer.parallaxY || 0) > 0.002
    ))
  );
}

export function camMoves(cam, effects = null) {
  return Boolean(
    effects?.includes?.("rack_focus") ||
    effects?.includes?.("look_3d") ||
    effects?.includes?.("dolly_focus") ||
    (cam && (
      cam.blur || cam.shake ||
      Math.abs(cam.tx || 0) > 0.001 ||
      Math.abs(cam.ty || 0) > 0.001 ||
      Math.abs((cam.scale ?? 1) - 1) > 0.001 ||
      Math.abs(cam.angle || 0) > 0.001 ||
      Math.abs(cam.orbitX || 0) > 0.002 ||
      Math.abs(cam.orbitY || 0) > 0.002
    ))
  );
}

export function pointerEngaged(pointer) {
  return Boolean(
    pointer && (
      ((pointer.active ?? 0) > 0.01 && pointer.mode === 1) ||
      Math.abs(pointer.parallaxX || 0) > 0.002 ||
      Math.abs(pointer.parallaxY || 0) > 0.002
    )
  );
}

export function is3dEmitterLayer(layer, shotRegions = null, hasDepth = true) {
  if (!hasDepth || !layer || typeof layer !== "object") return false;
  const rawMode = MASK_MODE_IDS[layer.mode || "full_frame"] ?? 0;
  const lightId = LIGHT_IDS[layer.preset] || 0;
  if (ATMO_IDS[layer.preset] || !EMITTER_LIGHT_IDS.has(lightId)) return false;
  // Explicit "emit" mode radiates 3D light from any segmented object regardless of label/role.
  if (rawMode === 4) return true;
  // Legacy compatibility: "inside" on a light_source region for practical lights also radiates in 3D.
  if (rawMode !== 1 || !LEGACY_INSIDE_EMITTER_IDS.has(lightId)) return false;
  if (typeof layer.region_role === "string" && layer.region_role) {
    return layer.region_role.toLowerCase() === "light_source";
  }
  const ids = Array.isArray(layer.region_ids) && layer.region_ids.length
    ? layer.region_ids
    : (layer.region_id ? [layer.region_id] : []);
  if (!ids.length || !Array.isArray(shotRegions)) return false;
  for (let i = 0; i < ids.length; i++) {
    const id = ids[i];
    let matched = false;
    for (let j = 0; j < shotRegions.length; j++) {
      const reg = shotRegions[j];
      if (reg && reg.id === id) {
        matched = String(reg.role || "").toLowerCase() === "light_source";
        break;
      }
    }
    if (!matched) return false;
  }
  return true;
}

export function hasLayerTrack(layer) {
  return Boolean(
    (Array.isArray(layer?.light_track) && layer.light_track.length >= 2) ||
    (Array.isArray(layer?.light_track_points) && layer.light_track_points.length >= 2) ||
    (Array.isArray(layer?.light_regions) && layer.light_regions.length >= 2)
  );
}

const lightStyleMemo = new WeakMap();

export function resolveLayerLightStyle(layer) {
  const hasTrack = hasLayerTrack(layer);
  const levelKey = layer.light_level;
  const motionKey = layer.light_motion;
  const typeKey = layer.light_type;
  const preset = layer.preset;
  const cached = lightStyleMemo.get(layer);
  if (
    cached &&
    cached.levelKey === levelKey &&
    cached.motionKey === motionKey &&
    cached.typeKey === typeKey &&
    cached.hasTrack === hasTrack &&
    cached.preset === preset
  ) {
    return cached.style;
  }
  const hasLevel = typeof levelKey === "string" && Object.hasOwn(LIGHT_LEVEL_IDS, levelKey);
  const hasMotion = typeof motionKey === "string" && Object.hasOwn(LIGHT_MOTION_IDS, motionKey);
  const hasType = typeof typeKey === "string" && Object.hasOwn(LIGHT_TYPE_IDS, typeKey);
  const style = (!hasLevel && !hasMotion && !hasType && !hasTrack)
    ? null
    : {
      levelId: hasLevel ? LIGHT_LEVEL_IDS[levelKey] : 0,
      motionId: hasMotion ? LIGHT_MOTION_IDS[motionKey] : (hasTrack ? 0 : (preset === "light_3d" ? 1 : 0)),
      typeId: hasType ? LIGHT_TYPE_IDS[typeKey] : 0,
      hasStyle: true,
    };
  lightStyleMemo.set(layer, { levelKey, motionKey, typeKey, hasTrack, preset, style });
  return style;
}

export function presetBloomStrength(atmoId, lightId) {
  if (lightId === 8 || lightId === 2 || lightId === 1 || atmoId === 6) return 0.32;
  if (
    lightId === 3 || lightId === 5 || lightId === 10 || lightId === 11 || lightId === 12 ||
    atmoId === 5 || atmoId === 9 || atmoId === 10
  ) return 0.20;
  if (lightId === 13) return 0.18;
  if (atmoId === 11) return 0.16;
  return 0;
}

export function transitionBloom(back, front, mode, fadeMix) {
  const t = clamp01(fadeMix);
  const mix = mode === 2 || mode === 3 ? t ** 3 * (t * (t * 6 - 15) + 10) : t;
  const crossover = mode === 2 && t > 0 && t < 1 ? 0.18 * Math.sin(Math.PI * t) : 0;
  return Math.max(back * (1 - mix) + front * mix, crossover);
}

export function shotBloomStrength(layers) {
  let strength = 0;
  if (!layers) return 0;
  for (let i = 0; i < layers.length; i++) {
    const layer = layers[i];
    const intensity = clamp01(layer.intensity ?? 1);
    if (!(intensity > 0.001)) continue;
    const atmo = layer.atmoId ?? ATMO_IDS[layer.preset];
    const light = layer.lightId ?? LIGHT_IDS[layer.preset];
    strength = Math.max(strength, intensity * presetBloomStrength(atmo, light));
  }
  return strength;
}

export function resolveLayersBloomStrength(layersA, layersB = null, transitionMode = 0, fadeMix = 0.5) {
  const back = shotBloomStrength(layersA);
  return layersB ? transitionBloom(back, shotBloomStrength(layersB), transitionMode, fadeMix) : back;
}

const lightTrackMemo = new WeakMap();

function compileLightTrack(rawPoints) {
  const rawLen = rawPoints.length;
  const cached = lightTrackMemo.get(rawPoints);
  if (cached && cached.rawLen === rawLen) {
    let unchanged = true;
    for (let i = 0; i < rawLen; i++) {
      const p = rawPoints[i];
      const s = cached.snap[i];
      if (!p || !s || p[0] !== s[0] || p[1] !== s[1] || p[2] !== s[2]) {
        unchanged = false;
        break;
      }
    }
    if (unchanged) return cached.compiled;
  }
  const pts = [];
  const snap = new Array(rawLen);
  for (let i = 0; i < rawLen; i++) {
    const p = rawPoints[i];
    snap[i] = Array.isArray(p) ? [p[0], p[1], p[2]] : null;
    if (!Array.isArray(p) || p.length < 2) continue;
    const u = Number(p[0]);
    const v = Number(p[1]);
    if (!Number.isFinite(u) || !Number.isFinite(v)) continue;
    const z = p.length >= 3 && Number.isFinite(Number(p[2])) && Number(p[2]) > 0.05 ? Number(p[2]) : 0;
    pts.push([clamp01(u), clamp01(v), z]);
  }
  const n = pts.length;
  let compiled = null;
  if (n >= 2) {
    const cumLen = new Float64Array(n);
    let total = 0;
    for (let i = 1; i < n; i++) {
      total += Math.max(0.02, Math.hypot(pts[i][0] - pts[i - 1][0], pts[i][1] - pts[i - 1][1]));
      cumLen[i] = total;
    }
    compiled = { pts, n, cumLen, total };
  }
  lightTrackMemo.set(rawPoints, { rawLen, snap, compiled });
  return compiled;
}

/**
 * Evaluate a smooth 3D moving light track (2..8 [u, v] or [u, v, z] waypoints) at shotProgress (0..1)
 * or looping seconds when shotProgress < 0. Uses arc-length Catmull-Rom spline on (u, v) and
 * diopter-linear interpolation on z (or z=0 to sample live metric depth at (u, v) like the manual 3D light).
 */
export function evaluateLightTrack(rawPoints, shotProgress = -1, seconds = 0) {
  if (!Array.isArray(rawPoints) || rawPoints.length < 2) return null;
  const track = compileLightTrack(rawPoints);
  if (!track) return null;
  const { pts, n, cumLen, total } = track;

  // Brief 5% hold at start & end of a shot, silky C2 quintic glide in between; smooth ping-pong in looping preview.
  let t;
  if (Number.isFinite(shotProgress) && shotProgress >= 0) {
    t = smootherstep((shotProgress - 0.05) / 0.90);
  } else {
    t = 0.5 - 0.5 * Math.cos((Number(seconds) || 0) * 0.65);
  }
  if (t <= 0) return { u: pts[0][0], v: pts[0][1], z: pts[0][2] };
  if (t >= 1) return { u: pts[n - 1][0], v: pts[n - 1][1], z: pts[n - 1][2] };

  const targetDist = t * total;
  let seg = 0;
  while (seg < n - 2 && cumLen[seg + 1] < targetDist) seg++;
  const segLen = Math.max(1e-4, cumLen[seg + 1] - cumLen[seg]);
  const s = clamp01((targetDist - cumLen[seg]) / segLen);

  let u, v;
  if (n === 2) {
    u = pts[0][0] + (pts[1][0] - pts[0][0]) * s;
    v = pts[0][1] + (pts[1][1] - pts[0][1]) * s;
  } else {
    const p0 = pts[Math.max(0, seg - 1)];
    const p1 = pts[seg];
    const p2 = pts[seg + 1];
    const p3 = pts[Math.min(n - 1, seg + 2)];
    const s2 = s * s;
    const s3 = s2 * s;
    u = 0.5 * ((2 * p1[0]) + (-p0[0] + p2[0]) * s + (2 * p0[0] - 5 * p1[0] + 4 * p2[0] - p3[0]) * s2 + (-p0[0] + 3 * p1[0] - 3 * p2[0] + p3[0]) * s3);
    v = 0.5 * ((2 * p1[1]) + (-p0[1] + p2[1]) * s + (2 * p0[1] - 5 * p1[1] + 4 * p2[1] - p3[1]) * s2 + (-p0[1] + 3 * p1[1] - 3 * p2[1] + p3[1]) * s3);
  }
  u = Math.max(0.02, Math.min(0.98, u));
  v = Math.max(0.02, Math.min(0.98, v));

  const zA = pts[seg][2];
  const zB = pts[seg + 1][2];
  let z = 0;
  if (zA > 0.05 && zB > 0.05) {
    const invA = 1 / Math.max(0.2, zA);
    const invB = 1 / Math.max(0.2, zB);
    z = 1 / Math.max(1e-4, invA + (invB - invA) * s);
  }
  return { u, v, z };
}

const regionChainMemo = new WeakMap();

export function resolveRegionChainPoints(regionIds, shotRegions) {
  if (!Array.isArray(regionIds) || regionIds.length < 2 || !Array.isArray(shotRegions) || !shotRegions.length) return null;
  const cached = regionChainMemo.get(regionIds);
  if (cached && cached.shotRegions === shotRegions && cached.len === regionIds.length && cached.regLen === shotRegions.length) {
    return cached.pts;
  }
  const byId = new Map();
  for (let i = 0; i < shotRegions.length; i++) {
    const reg = shotRegions[i];
    if (reg) byId.set(reg.id, reg);
  }
  const pts = [];
  for (let i = 0; i < regionIds.length; i++) {
    const reg = byId.get(regionIds[i]);
    if (!reg || !Array.isArray(reg.box) || reg.box.length !== 4) continue;
    const cx = (reg.box[0] + reg.box[2]) * 0.5;
    const cy = (reg.box[1] + reg.box[3]) * 0.5;
    if (Number.isFinite(Number(reg.depth_m)) && Number(reg.depth_m) > 0.05) {
      pts.push([cx, cy, Number(reg.depth_m)]);
    } else {
      pts.push([cx, cy]);
    }
  }
  const result = pts.length >= 2 ? pts : null;
  regionChainMemo.set(regionIds, { shotRegions, len: regionIds.length, regLen: shotRegions.length, pts: result });
  return result;
}

export function resolveLayerAnchor(layer, maskMode, shotProgress = -1, seconds = 0, shotRegions = null) {
  const trackPoints = (Array.isArray(layer.light_track) && layer.light_track.length >= 2)
    ? layer.light_track
    : ((Array.isArray(layer.light_track_points) && layer.light_track_points.length >= 2)
      ? layer.light_track_points
      : resolveRegionChainPoints(layer.light_regions, shotRegions));
  if (trackPoints) {
    const tracked = evaluateLightTrack(trackPoints, shotProgress, seconds);
    if (tracked) return tracked;
  }
  const explicitZ = Number.isFinite(Number(layer.anchor_z)) && Number(layer.anchor_z) > 0.05
    ? Number(layer.anchor_z)
    : (maskMode > 0 && Number.isFinite(Number(layer.region_depth_m)) ? Number(layer.region_depth_m) : 0);
  if (Array.isArray(layer.anchor) && layer.anchor.length === 2) {
    return { u: Number(layer.anchor[0]), v: Number(layer.anchor[1]), z: explicitZ };
  }
  if (maskMode === 1 && layer.preset === "water_reflection" && Array.isArray(layer.region_box) && layer.region_box.length === 4) {
    const [x0, y0, x1] = layer.region_box;
    return { u: (x0 + x1) * 0.5, v: Math.max(0.04, y0), z: layer.region_depth_m ?? 0 };
  }
  if (maskMode === 1 && layer.preset === "sunbeams" && Array.isArray(layer.region_box) && layer.region_box.length === 4) {
    const [x0, y0, x1, y1] = layer.region_box;
    return { u: (x0 + x1) * 0.5, v: Math.max(0.03, y0 * 0.72 + y1 * 0.28), z: layer.region_depth_m ?? 0 };
  }
  if (maskMode > 0 && Array.isArray(layer.region_center) && layer.region_center.length === 2) {
    return { u: Number(layer.region_center[0]), v: Number(layer.region_center[1]), z: explicitZ };
  }
  return null;
}

// A combined pass has one shared anchor. Only merge an anchored light
// with atmosphere that ignores that anchor.
export function compatibleAnchors(prev, atmoId, anchor) {
  if (!prev.anchor && !anchor) return true;
  const atmosphericAnchor = atmoId ? anchor : prev.anchor;
  const atmosphere = atmoId || prev.atmoId;
  return !atmosphericAnchor && atmosphere !== ATMO_IDS.sunbeams && atmosphere !== ATMO_IDS.smoke;
}
