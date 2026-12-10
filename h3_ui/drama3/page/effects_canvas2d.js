// Deterministic Canvas 2D fallback renderer for Sound Stage visual effects.
// Used for card thumbnails, environments without WebGPU, and Canvas 2D masked stacks.

import {parseLightColor} from "./effects_webgpu.js";

const fraction = (value) => value - Math.floor(value);
const clamp01 = (value) => Math.max(0, Math.min(1, value));
const round3 = (value) => (Math.round(value * 1000) / 1000) || 0;

// Precomputed Float32Array seed tables for deterministic, zero-hash particle loops.
const MAX_PARTICLES = 120;
const SEEDS = new Float32Array(MAX_PARTICLES);
const DEPTHS = new Float32Array(MAX_PARTICLES);
const PHASES = new Float32Array(MAX_PARTICLES);
for (let i = 0; i < MAX_PARTICLES; i++) {
  const s = fraction(Math.sin(i * 127.1 + 7) * 43758.5453);
  SEEDS[i] = s;
  DEPTHS[i] = 0.35 + s * 0.65;
  PHASES[i] = fraction(i * 0.618034);
}

let sprites = null;
const patternCache = new WeakMap();
const gradientCache = new WeakMap();

const PETAL_SHADE_STEPS = 6;
const PETAL_PALETTE = [0, 1].map((kind) =>
  Array.from({length: PETAL_SHADE_STEPS}, (_, step) => {
    const shade = 0.80 + 0.20 * (step / (PETAL_SHADE_STEPS - 1));
    const base = kind === 0 ? [245, 154, 108] : [250, 188, 204];
    return `rgb(${Math.round(base[0] * shade)},${Math.round(base[1] * shade)},${Math.round(base[2] * shade)})`;
  })
);

function getCachedGradient(ctx, key, dimsKey, build) {
  if (typeof CanvasRenderingContext2D !== "function" || !(ctx instanceof CanvasRenderingContext2D)) {
    return build();
  }
  let perCtx = gradientCache.get(ctx);
  if (!perCtx) {
    perCtx = {};
    gradientCache.set(ctx, perCtx);
  }
  const entry = perCtx[key];
  if (entry && entry.dimsKey === dimsKey) return entry.grad;
  const grad = build();
  if (grad) perCtx[key] = { dimsKey, grad };
  return grad;
}

function makeSprite(width, height, paint) {
  const c = globalThis.document?.createElement?.("canvas");
  if (!c) return null;
  c.width = width;
  c.height = height;
  const ctx = c.getContext("2d");
  if (!ctx) return null;
  paint(ctx, width, height);
  return c;
}

function radialSprite(size, stops) {
  return makeSprite(size, size, (ctx, s) => {
    const g = ctx.createRadialGradient(s / 2, s / 2, 0, s / 2, s / 2, s / 2);
    for (const [offset, color] of stops) g.addColorStop(offset, color);
    ctx.fillStyle = g;
    ctx.fillRect(0, 0, s, s);
  });
}

function getSprites() {
  if (sprites !== null || !globalThis.document?.createElement) return sprites;
  const fog = radialSprite(128, [[0, "rgba(218,230,235,0.28)"], [0.55, "rgba(218,230,235,0.10)"], [1, "rgba(218,230,235,0)"]]);
  const smoke = radialSprite(128, [[0, "rgba(128,136,146,0.28)"], [0.5, "rgba(116,124,134,0.12)"], [1, "rgba(110,118,128,0)"]]);
  const snow = radialSprite(32, [[0, "rgba(248,252,255,0.95)"], [0.45, "rgba(240,248,255,0.45)"], [1, "rgba(240,248,255,0)"]]);
  const ember = radialSprite(32, [[0, "rgba(255,220,120,0.98)"], [0.35, "rgba(255,130,45,0.65)"], [1, "rgba(255,80,20,0)"]]);
  const firefly = radialSprite(32, [[0, "rgba(255,248,165,0.96)"], [0.42, "rgba(182,250,105,0.52)"], [1, "rgba(150,240,80,0)"]]);
  const caustic = radialSprite(64, [[0, "rgba(105,228,255,0.22)"], [0.55, "rgba(85,205,240,0.08)"], [1, "rgba(65,180,225,0)"]]);
  const bubble = makeSprite(24, 24, (ctx, s) => {
    const r = s * 0.42, cx = s / 2, cy = s / 2;
    const g = ctx.createRadialGradient(cx, cy, r * 0.4, cx, cy, r);
    g.addColorStop(0, "rgba(205,246,255,0.05)");
    g.addColorStop(0.75, "rgba(205,246,255,0.28)");
    g.addColorStop(0.95, "rgba(235,252,255,0.65)");
    g.addColorStop(1, "rgba(205,246,255,0)");
    ctx.fillStyle = g;
    ctx.beginPath();
    ctx.arc(cx, cy, r, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "rgba(255,255,255,0.85)";
    ctx.beginPath();
    ctx.arc(cx - r * 0.32, cy - r * 0.32, r * 0.16, 0, Math.PI * 2);
    ctx.fill();
  });
  const grain = makeSprite(128, 128, (ctx, s) => {
    const img = ctx.createImageData(s, s);
    for (let i = 0; i < img.data.length; i += 4) {
      const idx = i >> 2;
      const rnd = fraction(Math.sin(idx * 12.9898 + 78.233) * 43758.5453);
      const v = rnd >= 0.5 ? 255 : 0;
      const a = Math.round(Math.abs(rnd - 0.5) * 2 * 22);
      img.data[i] = v; img.data[i + 1] = v; img.data[i + 2] = v; img.data[i + 3] = a;
    }
    ctx.putImageData(img, 0, 0);
  });
  const scanline = makeSprite(1, 3, (ctx) => {
    ctx.fillStyle = "rgba(10,22,32,0.14)";
    ctx.fillRect(0, 0, 1, 1);
  });
  sprites = fog && snow && ember ? { fog, smoke, snow, ember, firefly, caustic, bubble, grain, scanline } : false;
  return sprites;
}

function getCachedPattern(ctx, key, tile) {
  if (!tile || !ctx.createPattern) return null;
  let perCtx = patternCache.get(ctx);
  if (!perCtx) {
    perCtx = {};
    patternCache.set(ctx, perCtx);
  }
  if (!(key in perCtx)) {
    perCtx[key] = ctx.createPattern(tile, "repeat") || null;
  }
  return perCtx[key];
}

export function withComposite(ctx, mode, draw) {
  if (!ctx.save || !ctx.restore) return draw();
  ctx.save();
  ctx.globalCompositeOperation = mode;
  try { draw(); } finally { ctx.restore(); }
}

function withPreservedAlpha(ctx, draw) {
  const prevAlpha = typeof ctx.globalAlpha === "number" && Number.isFinite(ctx.globalAlpha) ? ctx.globalAlpha : 1;
  try { draw(prevAlpha); } finally { ctx.globalAlpha = prevAlpha; }
}

function fillRadial(ctx, cx, cy, r0, r1, stops, fallbackStyle, w, h) {
  if (ctx.createRadialGradient) {
    const grad = ctx.createRadialGradient(cx, cy, r0, cx, cy, r1);
    for (const [offset, color] of stops) grad.addColorStop(offset, color);
    ctx.fillStyle = grad;
  } else if (fallbackStyle) {
    ctx.fillStyle = fallbackStyle;
  } else {
    return;
  }
  ctx.fillRect(0, 0, w, h);
}

function paintVignette(ctx, _t, _cueT, w, h) {
  const gradient = getCachedGradient(ctx, "vignette", `${w}x${h}`, () => {
    const g = ctx.createRadialGradient(w / 2, h / 2, Math.min(w, h) * 0.22,
      w / 2, h / 2, Math.max(w, h) * 0.68);
    g.addColorStop(0, "rgba(0,0,0,0)");
    g.addColorStop(0.55, "rgba(0,0,0,0.14)");
    g.addColorStop(1, "rgba(0,0,0,0.54)");
    return g;
  });
  ctx.fillStyle = gradient;
  ctx.fillRect(0, 0, w, h);
}

function paintSpotlight(ctx, t, _cueT, w, h, _shotSeed, shiftX, shiftY) {
  const cx = w * (0.5 + Math.sin(t * 0.28) * 0.035) + shiftX;
  const cy = h * 0.48 + shiftY;
  fillRadial(ctx, cx, cy, Math.min(w, h) * 0.12, Math.max(w, h) * 0.62, [
    [0, "rgba(6,8,14,0)"], [0.58, "rgba(6,8,14,0.22)"], [1, "rgba(6,8,14,0.56)"],
  ], null, w, h);
  withComposite(ctx, "screen", () => {
    fillRadial(ctx, cx, h * 0.36 + shiftY, 0, Math.max(w, h) * 0.48, [
      [0, "rgba(255,240,204,0.15)"], [0.55, "rgba(255,232,184,0.06)"], [1, "rgba(255,225,170,0)"],
    ], "rgba(255,240,204,0.12)", w, h);
  });
}

function paintWarmGlow(ctx, t, _cueT, w, h, _shotSeed, shiftX, shiftY) {
  const pulse = 0.085 + Math.sin(t * 0.8) * 0.03;
  withComposite(ctx, "screen", () => {
    const cx = w * (0.5 + Math.sin(t * 0.22) * 0.06) + shiftX;
    const cy = h * (0.42 + Math.cos(t * 0.18) * 0.04) + shiftY;
    fillRadial(ctx, cx, cy, 0, Math.max(w, h) * 0.72, [
      [0, `rgba(255,196,112,${round3(pulse * 1.6)})`],
      [0.55, `rgba(255,162,72,${round3(pulse * 0.75)})`],
      [1, "rgba(255,140,50,0)"],
    ], `rgba(255,177,85,${pulse})`, w, h);
  });
}

function paintColdTint(ctx, t, _cueT, w, h) {
  const pulse = 0.09 + Math.sin(t * 0.5) * 0.02;
  fillRadial(ctx, w * 0.5, h * 0.35, Math.min(w, h) * 0.1, Math.max(w, h) * 0.75, [
    [0, `rgba(110,165,235,${round3(pulse * 0.45)})`],
    [1, `rgba(48,96,175,${round3(pulse * 1.45)})`],
  ], `rgba(80,130,210,${pulse})`, w, h);
}

function paintFlicker(ctx, t, _cueT, w, h, _shotSeed, shiftX, shiftY) {
  const wave = 0.5 + 0.3 * Math.sin(t * 7.3) + 0.2 * Math.sin(t * 13.1);
  const alpha = round3(0.035 + wave * 0.075);
  withComposite(ctx, "screen", () => {
    const cx = w * (0.5 + Math.sin(t * 5.1) * 0.02) + shiftX;
    const cy = h * 0.62 + shiftY;
    fillRadial(ctx, cx, cy, 0, Math.max(w, h) * 0.65, [
      [0, `rgba(255,168,76,${round3(alpha * 1.7)})`],
      [1, "rgba(255,120,40,0)"],
    ], `rgba(255,160,72,${alpha})`, w, h);
  });
}

function paintFilmGrain(ctx, t, _cueT, w, h) {
  const tile = getSprites()?.grain;
  const frame = Math.floor(t * 24);
  const pattern = tile && ctx.save && ctx.restore ? getCachedPattern(ctx, "grain", tile) : null;
  if (pattern) {
    const ox = Math.floor(fraction(Math.sin(frame * 12.9898) * 43758.5453) * 128);
    const oy = Math.floor(fraction(Math.cos(frame * 78.233) * 19341.123) * 128);
    ctx.save();
    ctx.translate?.(-ox, -oy);
    ctx.fillStyle = pattern;
    ctx.fillRect(ox, oy, w + ox, h + oy);
    ctx.restore();
    return;
  }
  ctx.fillStyle = `rgba(128,128,128,${round3(0.03 + (frame % 3) * 0.01)})`;
  ctx.fillRect(0, 0, w, h);
}

function paintDreamBloom(ctx, t, _cueT, w, h, _shotSeed, shiftX, shiftY) {
  const pulse = 0.14 + Math.sin(t * 0.55) * 0.03;
  withComposite(ctx, "screen", () => {
    fillRadial(ctx, w * 0.5 + shiftX, h * 0.45 + shiftY, 0, Math.max(w, h) * 0.72, [
      [0, `rgba(250,225,245,${round3(pulse)})`],
      [0.6, `rgba(245,215,240,${round3(pulse * 0.55)})`],
      [1, "rgba(240,210,235,0)"],
    ], `rgba(250,225,245,${round3(pulse * 0.6)})`, w, h);
  });
}

function paintScanlines(ctx, t, _cueT, w, h) {
  const pattern = getCachedPattern(ctx, "scanline", getSprites()?.scanline);
  if (pattern) {
    ctx.fillStyle = pattern;
    ctx.fillRect(0, 0, w, h);
  } else {
    ctx.fillStyle = "rgba(10,22,32,0.14)";
    for (let y = 0; y < h; y += 3) {
      ctx.fillRect(0, y, w, 1);
    }
  }
  const barY = fraction(t * 0.08) * h;
  ctx.fillStyle = "rgba(90,215,242,0.06)";
  ctx.fillRect(0, barY, w, Math.max(4, h * 0.04));
}

function paintSurgeFlash(effect, ctx, t, cueT, w, h, shotSeed, shiftX, shiftY, lightCueT = -1) {
  const seedOffset = shotSeed > 0 ? fraction(Math.sin(shotSeed * 91.7 + 13.3) * 43758.5453) * 4.5 : 0;
  const boltX = shotSeed > 0 ? 0.22 + fraction(Math.sin(shotSeed * 47.3) * 43758.5453) * 0.56 : 0.52;
  let alpha = 0;
  if (effect === "flash") {
    alpha = Math.max(0, 1 - cueT / 0.45) * 0.35;
  } else if (lightCueT >= 0) {
    const primary = Math.max(0, 1 - Math.abs(lightCueT - 0.05) / 0.11) * 0.34;
    const echo = Math.max(0, 1 - Math.abs(lightCueT - 0.22) / 0.09) * 0.16;
    alpha = Math.max(primary, echo);
  } else {
    const phase = (t + seedOffset) % 7;
    const primary = Math.max(0, 1 - Math.abs(phase - 0.12) / 0.12) * 0.32;
    const echo = Math.max(0, 1 - Math.abs(phase - 0.30) / 0.08) * 0.14;
    alpha = Math.max(primary, echo);
  }
  withComposite(ctx, "screen", () => {
    if (effect === "lightning" && alpha > 0 && ctx.createRadialGradient) {
      const bx = w * boltX + shiftX;
      const by = h * 0.15 + shiftY;
      const bloom = ctx.createRadialGradient(bx, by, 0, bx, h * 0.2 + shiftY, Math.max(w, h) * 0.75);
      bloom.addColorStop(0, `rgba(235,245,255,${round3(alpha * 0.75)})`);
      bloom.addColorStop(1, "rgba(180,210,255,0)");
      ctx.fillStyle = bloom;
      ctx.fillRect(0, 0, w, h);
    }
    ctx.fillStyle = `rgba(225,237,255,${alpha})`;
    ctx.fillRect(0, 0, w, h);
  });
}

const light2dColorCache = new Map();

function resolve2dColor(color, fallback = [255, 204, 132]) {
  if (typeof color !== "string") return fallback;
  const cached = light2dColorCache.get(color);
  if (cached !== undefined) return cached || fallback;
  const rgb = parseLightColor(color);
  const resolved = rgb ? [Math.round(rgb[0] * 255), Math.round(rgb[1] * 255), Math.round(rgb[2] * 255)] : null;
  if (light2dColorCache.size < 64) light2dColorCache.set(color, resolved);
  return resolved || fallback;
}

function paintLight3d(ctx, t, _cueT, w, h, shotSeed, shiftX, shiftY, _lightCueT = -1, layer = null) {
  const [r, g, b] = resolve2dColor(layer?.color, [255, 206, 138]);
  const motion = layer?.light_motion || "breathe";
  const level = layer?.light_level || "balanced";
  let dx = 0, dy = 0, energy = 1;
  if (motion === "breathe") {
    dx = Math.sin(t * 0.42 + shotSeed) * 0.022;
    dy = Math.cos(t * 0.34 + shotSeed) * 0.015;
    energy = 0.86 + 0.22 * Math.sin(t * 1.15 + shotSeed);
  } else if (motion === "flicker") {
    const fw = 0.5 + 0.24 * Math.sin(t * 6.9) + 0.16 * Math.sin(t * 12.1 + 1.4);
    energy = 0.58 + 0.65 * fw;
  } else if (motion === "sweep") {
    const sweepU = 0.5 - 0.5 * Math.cos(t * 0.85 + shotSeed);
    dx = -0.32 + 0.64 * sweepU;
    dy = -0.05 * Math.sin(Math.PI * sweepU);
  } else if (motion === "orbit") {
    const ph = t * 0.68 + shotSeed * 1.7;
    dx = Math.sin(ph) * 0.18;
    dy = Math.cos(ph * 0.72) * 0.10;
  } else if (motion === "pulse") {
    energy = 0.45 + 0.78 * Math.pow(0.5 + 0.5 * Math.sin(t * 2.15 + shotSeed - 1.2), 2.1);
  }
  const levelAlpha = level === "subtle" ? 0.16 : level === "dramatic" ? 0.28 : level === "bright" ? 0.34 : 0.24;
  const anchorU = Array.isArray(layer?.anchor) ? layer.anchor[0] : 0.5;
  const anchorV = Array.isArray(layer?.anchor) ? layer.anchor[1] : 0.44;
  const cx = w * clamp01(anchorU + dx) + shiftX;
  const cy = h * clamp01(anchorV + dy) + shiftY;
  const alpha = round3(Math.min(0.48, levelAlpha * energy));
  withComposite(ctx, "screen", () => {
    const radius = Math.max(w, h) * (level === "dramatic" ? 0.56 : level === "bright" ? 0.84 : 0.68);
    fillRadial(ctx, cx, cy, 0, radius, [
      [0, `rgba(${r},${g},${b},${alpha})`],
      [0.5, `rgba(${r},${g},${b},${round3(alpha * 0.42)})`],
      [1, `rgba(${r},${g},${b},0)`],
    ], `rgba(${r},${g},${b},${alpha})`, w, h);
  });
}

function paintEnvLight(ctx, t, _cueT, w, h, shotSeed, shiftX, shiftY, _lightCueT = -1, layer = null) {
  const [r, g, b] = resolve2dColor(layer?.color, [255, 246, 229]);
  const motion = layer?.light_motion || "steady";
  const level = layer?.light_level || "balanced";
  const luma = (0.299 * r + 0.587 * g + 0.114 * b) / 255;
  let nightAmt = Math.max(0, Math.min(1, (0.68 - luma) * 1.45 + Math.max(0, (b - r) / 255) * 0.65));
  if (motion === "day_to_night") nightAmt = clamp01((t % 6) / 6);
  else if (motion === "night_to_day") nightAmt = 1 - clamp01((t % 6) / 6);
  const darkAlpha = round3(nightAmt * (level === "dramatic" ? 0.42 : level === "subtle" ? 0.16 : 0.28));
  if (darkAlpha > 0.01) {
    ctx.fillStyle = `rgba(18,30,58,${darkAlpha})`;
    ctx.fillRect(0, 0, w, h);
  }
  const topAlpha = round3((level === "bright" ? 0.28 : level === "subtle" ? 0.12 : 0.20) * (1 - nightAmt * 0.45));
  const sweepDx = motion === "sweep" ? (-0.28 + 0.56 * (0.5 - 0.5 * Math.cos(t * 0.72 + shotSeed))) : 0;
  const cx = w * clamp01((Array.isArray(layer?.anchor) ? layer.anchor[0] : 0.45) + sweepDx) + shiftX;
  withComposite(ctx, "screen", () => {
    if (ctx.createLinearGradient) {
      const grad = ctx.createLinearGradient(cx, 0, cx, h * 0.85);
      grad.addColorStop(0, `rgba(${r},${g},${b},${topAlpha})`);
      grad.addColorStop(1, `rgba(${r},${g},${b},0)`);
      ctx.fillStyle = grad;
    } else {
      ctx.fillStyle = `rgba(${r},${g},${b},${topAlpha})`;
    }
    ctx.fillRect(0, 0, w, h);
  });
}

function paintMemoryGrade(ctx, t, _cueT, w, h, shotSeed, shiftX, shiftY, _lightCueT = -1, layer = null) {
  const [r, g, b] = resolve2dColor(layer?.color, [242, 208, 162]);
  const level = layer?.light_level || "balanced";
  const motion = layer?.light_motion || "breathe";
  const breathe = motion === "flicker"
    ? (0.86 + 0.14 * Math.sin(t * 7.2 + shotSeed))
    : (0.94 + 0.06 * Math.sin(t * 0.85 + shotSeed));
  const washAlpha = round3((level === "subtle" ? 0.12 : level === "dramatic" ? 0.24 : 0.18) * breathe);
  withComposite(ctx, "screen", () => {
    fillRadial(ctx, w * 0.5 + shiftX * 0.4, h * 0.46 + shiftY * 0.4, 0, Math.max(w, h) * 0.76, [
      [0, `rgba(${r},${g},${b},${washAlpha})`],
      [0.62, `rgba(${r},${g},${b},${round3(washAlpha * 0.58)})`],
      [1, `rgba(${r},${g},${b},0)`],
    ], `rgba(${r},${g},${b},${round3(washAlpha * 0.7)})`, w, h);
  });
  const vigAlpha = level === "subtle" ? 0.26 : level === "dramatic" ? 0.46 : 0.36;
  fillRadial(ctx, w * 0.5, h * 0.5, Math.min(w, h) * 0.24, Math.max(w, h) * 0.70, [
    [0, "rgba(44,32,22,0)"],
    [0.58, `rgba(44,32,22,${round3(vigAlpha * 0.28)})`],
    [1, `rgba(34,24,16,${round3(vigAlpha)})`],
  ], `rgba(40,28,18,${round3(vigAlpha * 0.25)})`, w, h);
}

const LIGHT_PAINTERS = {
  vignette: paintVignette,
  spotlight: paintSpotlight,
  warm_glow: paintWarmGlow,
  cold_tint: paintColdTint,
  flicker: paintFlicker,
  film_grain: paintFilmGrain,
  dream_bloom: paintDreamBloom,
  scanlines: paintScanlines,
  light_3d: paintLight3d,
  env_light: paintEnvLight,
  memory_grade: paintMemoryGrade,
  lightning: (ctx, t, cueT, w, h, shotSeed, shiftX, shiftY, lightCueT) => paintSurgeFlash("lightning", ctx, t, cueT, w, h, shotSeed, shiftX, shiftY, lightCueT),
  flash: (ctx, t, cueT, w, h, shotSeed, shiftX, shiftY) => paintSurgeFlash("flash", ctx, t, cueT, w, h, shotSeed, shiftX, shiftY),
};

function paintCloud(effect, ctx, t, w, h, shiftX = 0, shiftY = 0) {
  const smoke = effect === "smoke";
  const sprite = smoke ? getSprites()?.smoke : getSprites()?.fog;
  const useSprite = Boolean(sprite && ctx.drawImage);
  const draw = (baseAlpha) => {
    const cloudAlpha = baseAlpha * (smoke ? 0.55 : 0.65);
    if (useSprite) ctx.globalAlpha = cloudAlpha;
    for (let i = 0; i < 6; i++) {
      const dir = i % 2 === 0 ? 1 : -1;
      const speed = 0.012 + (i % 3) * 0.006;
      const x = (smoke
        ? (fraction(i * 0.193 + Math.sin(t * 0.25 + i) * 0.05 + dir * t * 0.008) * 1.3 - 0.15) * w
        : (fraction(i * 0.213 + dir * t * speed) * 1.9 - 0.45) * w) + shiftX;
      const y = (smoke
        ? (1.05 - fraction(i * 0.17 + t * (0.045 + (i % 3) * 0.015)) * 1.15) * h
        : (0.38 + i * 0.11 + Math.sin(t * 0.18 + i) * 0.025) * h) + shiftY;
      const radius = w * (smoke ? 0.32 + (i % 3) * 0.08 : 0.42 + (i % 3) * 0.1);
      if (useSprite) {
        ctx.drawImage(sprite, x - radius, y - radius, radius * 2, radius * 2);
      } else {
        const gradient = ctx.createRadialGradient(x, y, 0, x, y, radius);
        const base = smoke ? "128,136,146" : "218,230,235";
        gradient.addColorStop(0, `rgba(${base},${0.12 + (i % 2) * 0.04})`);
        gradient.addColorStop(0.6, `rgba(${base},0.05)`);
        gradient.addColorStop(1, `rgba(${base},0)`);
        ctx.fillStyle = gradient;
        ctx.fillRect(0, 0, w, h);
      }
    }
  };
  if (useSprite) withPreservedAlpha(ctx, draw);
  else draw(1);
}

function paintSunbeams(ctx, t, w, h, shiftX = 0, shiftY = 0) {
  withComposite(ctx, "screen", () => {
    const originX = w * 0.22 + shiftX;
    for (let i = 0; i < 5; i++) {
      const sway = Math.sin(t * 0.18 + i * 1.35) * 0.045;
      const topX = originX + (i * 0.13 + sway) * w;
      const bottomSpread = (0.18 + i * 0.22 + sway * 1.6) * w;
      const beamW = w * (0.12 + (i % 2) * 0.055);
      const alpha = round3(0.058 + 0.028 * Math.sin(t * 0.42 + i * 1.1));
      const g = ctx.createLinearGradient?.(topX, 0, originX + bottomSpread, h);
      if (g) {
        g.addColorStop(0, `rgba(255,238,192,${alpha})`);
        g.addColorStop(0.68, `rgba(255,230,175,${round3(alpha * 0.32)})`);
        g.addColorStop(1, "rgba(255,225,165,0)");
        ctx.fillStyle = g;
      } else {
        ctx.fillStyle = `rgba(255,236,188,${alpha})`;
      }
      ctx.beginPath();
      ctx.moveTo(topX - beamW * 0.32, 0);
      ctx.lineTo(topX + beamW * 0.32, 0);
      ctx.lineTo(originX + bottomSpread + beamW * 0.95, h);
      ctx.lineTo(originX + bottomSpread - beamW * 0.55, h);
      ctx.closePath();
      ctx.fill();
    }
  });
}

function paintPetals(ctx, t, w, h, shiftX = 0, shiftY = 0) {
  const scale = Math.max(0.5, w / 960);
  const count = 36;
  withPreservedAlpha(ctx, (baseAlpha) => {
    for (let i = 0; i < count; i++) {
      const seed = SEEDS[i];
      const depth = DEPTHS[i];
      const y = fraction(seed + t * 0.11 * depth) * (h + 36) - 18 + shiftY * depth;
      const x = fraction(PHASES[i] + t * 0.06 * depth + Math.sin(t * 1.1 + i) * 0.035) * w + shiftX * depth;
      const r = (4.2 + seed * 3.0) * depth * scale;
      const angle = t * (1.2 + seed * 1.4) + i;
      const flip = Math.cos(t * (1.5 + seed * 1.3) + i * 0.9);
      const tumble = 0.28 + 0.72 * Math.abs(flip);
      const shadeIdx = Math.min(PETAL_SHADE_STEPS - 1, Math.max(0, Math.round((flip * 0.5 + 0.5) * (PETAL_SHADE_STEPS - 1))));
      const kind = i % 3 === 0 ? 0 : 1;
      ctx.globalAlpha = baseAlpha * clamp01(depth * (kind === 0 ? 0.74 : 0.78));
      ctx.beginPath();
      ctx.fillStyle = PETAL_PALETTE[kind][shadeIdx];
      if (ctx.ellipse) {
        ctx.ellipse(x, y, r, r * 0.62 * tumble, angle, 0, Math.PI * 2);
      } else {
        ctx.arc(x, y, r * 0.7, 0, Math.PI * 2);
      }
      ctx.fill();
    }
  });
}

function paintUnderwater(ctx, t, w, h, shiftX = 0, shiftY = 0) {
  const scale = Math.max(0.5, w / 960);
  const loadedSprites = getSprites();
  const causticSprite = loadedSprites?.caustic;
  const bubbleSprite = loadedSprites?.bubble;
  const useCausticSprite = Boolean(causticSprite && ctx.drawImage);
  const useBubbleSprite = Boolean(bubbleSprite && ctx.drawImage);
  const paintBody = (baseAlpha) => {
    for (let i = 0; i < 4; i++) {
      const cx = (0.18 + i * 0.22 + Math.sin(t * 0.45 + i * 1.3) * 0.06) * w + shiftX;
      const cy = (0.18 + Math.cos(t * 0.35 + i) * 0.05) * h + shiftY;
      const pulse = 0.23 + 0.11 * Math.sin(t * 0.8 + i);
      if (useCausticSprite) {
        const radius = w * 0.34;
        ctx.globalAlpha = baseAlpha * pulse;
        ctx.drawImage(causticSprite, cx - radius, cy - radius, radius * 2, radius * 2);
      } else {
        const alpha = round3(0.05 + 0.025 * Math.sin(t * 0.8 + i));
        if (ctx.createRadialGradient) {
          const g = ctx.createRadialGradient(cx, cy, 0, cx, cy, w * 0.34);
          g.addColorStop(0, `rgba(105,228,255,${alpha})`);
          g.addColorStop(1, "rgba(65,180,225,0)");
          ctx.fillStyle = g;
        } else {
          ctx.fillStyle = `rgba(105,228,255,${alpha})`;
        }
        ctx.fillRect(0, 0, w, h);
      }
    }
    const count = 44;
    for (let i = 0; i < count; i++) {
      const seed = SEEDS[i], depth = DEPTHS[i];
      const y = fraction(seed - t * 0.14 * depth) * (h + 32) - 16 + shiftY * depth;
      const wobble = Math.sin(t * (1.2 + seed) + i * 1.5) * 0.028;
      const x = fraction(PHASES[i] + wobble) * w + shiftX * depth;
      const radius = (1.6 + seed * 2.2) * depth * scale;
      if (useBubbleSprite) {
        const size = radius * 2.6;
        ctx.globalAlpha = baseAlpha * clamp01(depth * 0.85);
        ctx.drawImage(bubbleSprite, x - size / 2, y - size / 2, size, size);
      } else {
        ctx.beginPath();
        ctx.fillStyle = `rgba(205,246,255,${round3(depth * 0.62)})`;
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  };
  withComposite(ctx, "screen", () => {
    if (useCausticSprite || useBubbleSprite) withPreservedAlpha(ctx, paintBody);
    else paintBody(1);
  });
}

function paintFireflies(ctx, t, w, h, shiftX = 0, shiftY = 0) {
  const scale = Math.max(0.5, w / 960);
  const count = 32;
  const sprite = getSprites()?.firefly;
  const useSprite = Boolean(sprite && ctx.drawImage);
  const paintBody = (baseAlpha) => {
    for (let i = 0; i < count; i++) {
      const seed = SEEDS[i], depth = DEPTHS[i];
      const phase = PHASES[i] * Math.PI * 2;
      const x = fraction(PHASES[i] + Math.sin(t * (0.35 + seed * 0.3) + phase) * 0.08 + Math.sin(t * 0.9 + phase * 2) * 0.015) * w + shiftX * depth;
      const y = fraction(seed + Math.cos(t * (0.28 + seed * 0.25) + i) * 0.07 - t * 0.015 * depth) * h + shiftY * depth;
      const period = 2.6 + seed * 2.8;
      const cyc = fraction(t / period + PHASES[i] * 1.37);
      const rise = Math.min(1, Math.max(0, (cyc - 0.04) / 0.12));
      const decay = Math.exp(-Math.max(0, cyc - 0.16) * 5.2) * (1 - Math.min(1, Math.max(0, (cyc - 0.68) / 0.24)));
      const pulse = 0.10 + 0.90 * rise * decay;
      const radius = (2.0 + seed * 1.8) * depth * scale;
      const alpha = round3(depth * pulse * 0.88);
      if (useSprite) {
        const size = radius * 7.2;
        ctx.globalAlpha = baseAlpha * clamp01(alpha);
        ctx.drawImage(sprite, x - size / 2, y - size / 2, size, size);
      } else if (ctx.createRadialGradient) {
        const g = ctx.createRadialGradient(x, y, 0, x, y, radius * 3.6);
        g.addColorStop(0, `rgba(255,248,165,${alpha})`);
        g.addColorStop(0.45, `rgba(182,250,105,${round3(alpha * 0.55)})`);
        g.addColorStop(1, "rgba(150,240,80,0)");
        ctx.fillStyle = g;
        ctx.fillRect(x - radius * 3.6, y - radius * 3.6, radius * 7.2, radius * 7.2);
      } else {
        ctx.beginPath();
        ctx.fillStyle = `rgba(215,250,125,${alpha})`;
        ctx.arc(x, y, radius, 0, Math.PI * 2);
        ctx.fill();
      }
    }
  };
  withComposite(ctx, "screen", () => {
    if (useSprite) withPreservedAlpha(ctx, paintBody);
    else paintBody(1);
  });
}

const RAIN_LAYERS = [
  { minDepth: 0, maxDepth: 0.58, width: 0.55, minWidth: 0.7, style: "rgba(195,220,240,0.18)", speed: 0.76, slant: 4.5 },
  { minDepth: 0.58, maxDepth: 0.8, width: 0.9, minWidth: 0.9, style: "rgba(195,220,240,0.28)", speed: 0.94, slant: 5.5 },
  { minDepth: 0.8, maxDepth: 2, width: 1.25, minWidth: 1.15, style: "rgba(205,228,248,0.38)", speed: 1.16, slant: 6.5 },
].map((layer) => ({
  ...layer,
  indices: Array.from({length: 115}, (_, index) => index)
    .filter((index) => DEPTHS[index] >= layer.minDepth && DEPTHS[index] < layer.maxDepth),
}));

function paintRain(ctx, t, w, h, shiftX, shiftY, scale) {
  const gust = Math.sin(t * 0.42) * 0.55;
  for (const layer of RAIN_LAYERS) {
    ctx.beginPath();
    ctx.strokeStyle = layer.style;
    ctx.lineWidth = Math.max(layer.minWidth, layer.width * scale);
    for (const i of layer.indices) {
      const depth = DEPTHS[i];
      const seed = SEEDS[i];
      const y = fraction(seed + t * layer.speed * depth) * (h + 40) - 20 + shiftY * depth;
      const x = fraction(PHASES[i] - t * 0.13 * depth) * w + shiftX * depth;
      ctx.moveTo(x, y);
      ctx.lineTo(x - (layer.slant + gust) * depth * scale, y + (15 + seed * 12) * depth * scale);
    }
    ctx.stroke();
  }
  if (ctx.createLinearGradient) {
    const mist = getCachedGradient(ctx, "rainMist", String(h), () => {
      const g = ctx.createLinearGradient(0, h * 0.72, 0, h);
      if (!g) return null;
      g.addColorStop(0, "rgba(185,205,220,0)");
      g.addColorStop(1, "rgba(185,205,220,0.12)");
      return g;
    });
    if (mist) {
      ctx.fillStyle = mist;
      ctx.fillRect(0, h * 0.72, w, h * 0.28);
    }
  }
}

function paintParticles(effect, ctx, t, w, h, shiftX = 0, shiftY = 0) {
  const scale = Math.max(0.5, w / 960);
  if (effect === "rain") {
    paintRain(ctx, t, w, h, shiftX, shiftY, scale);
    return;
  }
  const ember = effect === "embers", dust = effect === "dust";
  const count = dust ? 38 : ember ? 56 : 64;
  const sprite = ember ? getSprites()?.ember : !dust ? getSprites()?.snow : null;
  const useSprite = Boolean(sprite && ctx.drawImage);
  const draw = () => {
    const paintLoop = (baseAlpha) => {
      for (let i = 0; i < count; i++) {
        const seed = SEEDS[i], depth = DEPTHS[i];
        const speed = ember ? -0.17 : dust ? -0.022 : 0.085;
        const y = fraction(seed + t * speed * depth) * (h + 36) - 18 + shiftY * depth;
        const drift = Math.sin(t * (ember ? 0.9 : 0.35) + i * 1.7) * (dust ? 0.025 : 0.04);
        const x = fraction(PHASES[i] + drift) * w + shiftX * depth;
        const radius = (dust ? 1.5 : ember ? 2.1 : 2.6) * depth * scale;
        if (useSprite) {
          const size = radius * (ember ? 5.2 : 4.4);
          const twinkle = ember ? (0.68 + 0.32 * Math.sin(t * 9.5 + i * 2.3)) : 1;
          ctx.globalAlpha = baseAlpha * clamp01(depth * (ember ? 0.95 * twinkle : 0.85));
          ctx.drawImage(sprite, x - size / 2, y - size / 2, size, size);
        } else {
          ctx.beginPath();
          ctx.fillStyle = ember ? `rgba(255,${Math.round(135 + seed * 95)},75,${round3(depth * 0.85)})`
            : dust ? `rgba(255,235,185,${round3(depth * 0.42)})`
            : `rgba(245,250,255,${round3(depth * 0.78)})`;
          ctx.arc(x, y, radius, 0, Math.PI * 2);
          ctx.fill();
        }
      }
    };
    if (useSprite) withPreservedAlpha(ctx, paintLoop);
    else paintLoop(1);
  };
  if (ember || dust) withComposite(ctx, "screen", draw);
  else draw();
}

function paintWaterReflection(_effect, ctx, t, w, h, shiftX = 0, shiftY = 0, layer = null, sourceCanvas = null) {
  const waterRatio = Array.isArray(layer?.anchor) && layer.anchor.length === 2
    ? clamp01(layer.anchor[1])
    : (Array.isArray(layer?.region_box) && layer.region_box.length === 4 ? clamp01(layer.region_box[1]) : 0.62);
  const waterY = Math.round(h * Math.max(0.08, Math.min(0.90, waterRatio)));
  const spanH = Math.max(1, h - waterY);

  if (sourceCanvas && ctx.drawImage && ctx.save && ctx.restore) {
    const bands = 18;
    withPreservedAlpha(ctx, (baseAlpha) => {
      for (let i = 0; i < bands; i++) {
        const u0 = i / bands;
        const u1 = (i + 1) / bands;
        const dstY = waterY + u0 * spanH;
        const bandH = Math.max(1, (u1 - u0) * spanH + 0.8);
        const srcY = Math.max(0, waterY - u1 * spanH * 0.94);
        const rippleX = Math.sin(t * 2.3 + (1 / (u0 + 0.12)) * 2.1) * (1.5 + u0 * 6.5) * (w / 640);
        const fresnel = 0.24 + 0.48 * Math.pow(u0, 0.78);
        ctx.globalAlpha = baseAlpha * fresnel;
        ctx.drawImage(sourceCanvas, 0, srcY, w, Math.min(waterY, bandH), rippleX, dstY, w, bandH);
      }
    });
  }

  if (ctx.createLinearGradient) {
    const g = ctx.createLinearGradient(0, waterY, 0, h);
    if (g) {
      g.addColorStop(0, "rgba(28,56,88,0.06)");
      g.addColorStop(1, "rgba(18,40,68,0.26)");
      ctx.fillStyle = g;
      ctx.fillRect(0, waterY, w, spanH);
    }
  } else {
    ctx.fillStyle = "rgba(24,48,78,0.16)";
    ctx.fillRect(0, waterY, w, spanH);
  }

  withComposite(ctx, "screen", () => {
    const scale = Math.max(0.5, w / 960);
    for (let i = 0; i < 16; i++) {
      const frac = Math.pow((i + 0.5) / 16, 1.45);
      const y = waterY + frac * spanH;
      const phase = t * 1.85 + i * 1.7;
      const cx = (fraction(PHASES[i] + Math.sin(phase * 0.35) * 0.08) * 0.84 + 0.08) * w + shiftX * 0.4;
      const halfLen = (18 + frac * 68 + Math.sin(phase) * 10) * scale;
      const alpha = round3((0.08 + 0.14 * frac) * (0.65 + 0.35 * Math.sin(phase)));
      ctx.fillStyle = `rgba(185,225,255,${alpha})`;
      ctx.fillRect(cx - halfLen, y + shiftY * 0.15, halfLen * 2, Math.max(1, 1.6 * scale * (0.6 + frac)));
    }
  });
}

function paintHeatHaze(_effect, ctx, t, w, h, shiftX = 0, shiftY = 0) {
  withComposite(ctx, "screen", () => {
    const topY = h * 0.22;
    if (ctx.createLinearGradient) {
      const mirage = ctx.createLinearGradient(0, topY, 0, h);
      if (mirage) {
        const pulse = round3(0.055 + 0.02 * Math.sin(t * 1.4));
        mirage.addColorStop(0, "rgba(255,232,195,0)");
        mirage.addColorStop(0.58, `rgba(255,226,182,${round3(pulse * 0.55)})`);
        mirage.addColorStop(1, `rgba(255,216,164,${pulse})`);
        ctx.fillStyle = mirage;
        ctx.fillRect(0, topY, w, h - topY);
      }
    }
    const scale = Math.max(0.5, w / 960);
    for (let i = 0; i < 9; i++) {
      const rise = fraction(SEEDS[i] - t * (0.12 + (i % 3) * 0.03));
      const y = h * (0.30 + rise * 0.68) + shiftY * 0.3;
      const x = (fraction(PHASES[i] + Math.sin(t * 1.3 + i) * 0.05) * 1.2 - 0.1) * w + shiftX * 0.3;
      const bandW = w * (0.24 + (i % 3) * 0.09);
      const bandH = (5 + (i % 4) * 3) * scale;
      const fade = Math.sin(Math.PI * rise);
      const alpha = round3(0.045 * fade);
      if (alpha > 0.004) {
        ctx.fillStyle = `rgba(255,235,198,${alpha})`;
        ctx.fillRect(x - bandW * 0.5, y, bandW, bandH);
      }
    }
  });
}

const ATMO_PAINTERS = {
  fog: paintCloud,
  smoke: paintCloud,
  sunbeams: (_effect, ctx, t, w, h, sx, sy) => paintSunbeams(ctx, t, w, h, sx, sy),
  petals: (_effect, ctx, t, w, h, sx, sy) => paintPetals(ctx, t, w, h, sx, sy),
  underwater: (_effect, ctx, t, w, h, sx, sy) => paintUnderwater(ctx, t, w, h, sx, sy),
  fireflies: (_effect, ctx, t, w, h, sx, sy) => paintFireflies(ctx, t, w, h, sx, sy),
  water_reflection: paintWaterReflection,
  heat_haze: (_effect, ctx, t, w, h, sx, sy) => paintHeatHaze(_effect, ctx, t, w, h, sx, sy),
};

export function paintLayer2D(ctx, atmospheres, lights, t, cueT, w, h, shotSeed, cam, lightCueT = -1, layer = null, sourceCanvas = null) {
  const shiftX = cam ? (cam.tx || 0) * 0.01 * w : 0;
  const shiftY = cam ? (cam.ty || 0) * 0.01 * h : 0;
  for (const effect of atmospheres) {
    const painter = ATMO_PAINTERS[effect] || paintParticles;
    painter(effect, ctx, t, w, h, shiftX, shiftY, layer, sourceCanvas);
  }
  for (const effect of lights) {
    LIGHT_PAINTERS[effect]?.(ctx, t, cueT, w, h, shotSeed, shiftX, shiftY, lightCueT, layer);
  }
}

export function paintTransition2D(ctx, frontCanvas, fadeMix, transitionMode, shotIndex, w, h, matteCtx = null) {
  const p = clamp01(fadeMix);
  const s = p * p * p * (p * (p * 6 - 15) + 10);
  if (transitionMode === "whip_pan") {
    const dir = (shotIndex & 1) ? 1 : -1;
    const vel = Math.sin(p * Math.PI);
    const shiftOut = dir * s * w * 0.72;
    const shiftIn = -dir * (1 - s) * w * 0.72;
    if (matteCtx) {
      matteCtx.clearRect(0, 0, w, h);
      matteCtx.drawImage(ctx.canvas, 0, 0);
      ctx.fillStyle = "#000";
      ctx.fillRect(0, 0, w, h);
      ctx.save();
      if (vel > 0.05) ctx.filter = `blur(${round3(vel * 12)}px)`;
      ctx.globalAlpha = 1 - s * 0.5;
      ctx.drawImage(matteCtx.canvas, shiftOut, 0);
      ctx.globalAlpha = 0.35 + 0.65 * s;
      ctx.drawImage(frontCanvas, shiftIn, 0);
      ctx.restore();
      return;
    }
  }
  if (transitionMode === "depth_dissolve" && matteCtx && matteCtx.createLinearGradient) {
    matteCtx.clearRect(0, 0, w, h);
    matteCtx.drawImage(frontCanvas, 0, 0);
    matteCtx.save();
    matteCtx.globalCompositeOperation = "destination-in";
    const sweepY = (1.15 - p * 1.3) * h;
    const band = Math.max(24, h * 0.28);
    const g = matteCtx.createLinearGradient(0, sweepY - band, 0, sweepY + band);
    g.addColorStop(0, `rgba(0,0,0,${round3(p * 0.35)})`);
    g.addColorStop(1, "rgba(0,0,0,1)");
    matteCtx.fillStyle = g;
    matteCtx.fillRect(0, 0, w, h);
    matteCtx.restore();
    ctx.save();
    ctx.drawImage(matteCtx.canvas, 0, 0);
    ctx.restore();
    return;
  }
  ctx.save();
  ctx.globalAlpha = transitionMode === "rack_dissolve" ? s : p;
  ctx.drawImage(frontCanvas, 0, 0);
  if (transitionMode === "rack_dissolve") {
    const halo = round3(Math.sin(p * Math.PI) * 0.10);
    if (halo > 0.005) {
      ctx.globalCompositeOperation = "screen";
      ctx.globalAlpha = 1;
      ctx.fillStyle = `rgba(255,244,226,${halo})`;
      ctx.fillRect(0, 0, w, h);
    }
  }
  ctx.restore();
}

export function blendLayer2D(ctx, layer, atmospheres, lights, t, cueT, weight, shotSeed, cam, lightCueT = -1) {
  if (!weight || (!atmospheres.length && !lights.length)) return;
  const {width, height} = layer.canvas;
  layer.clearRect(0, 0, width, height);
  paintLayer2D(layer, atmospheres, lights, t, cueT, width, height, shotSeed, cam, lightCueT);
  ctx.globalAlpha = weight;
  ctx.drawImage(layer.canvas, 0, 0);
}
