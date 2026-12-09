// WebGPU WGSL unified texture compositor, Depth Pro 2 volumetric/optical backend, and SAM-masked layer compositor.
// Automatically probed when navigator.gpu is available; falls back to Canvas 2D otherwise.

export const ATMO_IDS = {
  rain: 1, snow: 2, fog: 3, dust: 4, embers: 5, sunbeams: 6, smoke: 7, petals: 8,
  underwater: 9, fireflies: 10,
};

export const LIGHT_IDS = {
  lightning: 1, flash: 2, warm_glow: 3, cold_tint: 4, flicker: 5,
  vignette: 6, film_grain: 7, dream_bloom: 8, scanlines: 9, spotlight: 10,
};

const WGSL = /* wgsl */ `
struct Uniforms {
  // x: width, y: height, z: time, w: backTime
  timeParams: vec4f,
  // x: fadeMix (0..1), y: shotSeed, z: backShotSeed, w: texMode (0 = overlay, 1 = single tex, 2 = dissolve pair)
  mixParams: vec4f,
  // x: tx (fraction), y: ty (fraction), z: scale, w: shake (0..1)
  cam: vec4f,
  // x: backTx, y: backTy, z: backScale, w: backShake
  backCam: vec4f,
  // x: backTexW, y: backTexH, z: frontTexW, w: frontTexH
  texSizes: vec4f,
  // x: camAngleRad, y: camBlur (0..1), z: backCamAngleRad, w: backCamBlur (0..1)
  camExtra: vec4f,
  // x: cueTime, y: backCueTime, z: rackActive, w: backRackActive
  cueParams: vec4f,
  // x: atmo, y: light, z: backAtmo, w: backLight
  effectIds: vec4u,
  // x: hasDepth, y: depthStrength, z: invMin, w: invMax
  depthMeta0: vec4f,
  // x: subjectZ, y: rackStartZ, z: fPxNorm, w: parallaxScale
  depthMeta1: vec4f,
  // x: zP10, y: zP25, z: zP50, w: zP90
  depthMeta2: vec4f,
  // x: warmU, y: warmV, z: warmZ, w: warmStrength
  depthAnchors0: vec4f,
  // x: skyU, y: skyV, z: subjectU, w: subjectV
  depthAnchors1: vec4f,
  // Back-shot equivalents during dissolves
  backDepthMeta0: vec4f,
  backDepthMeta1: vec4f,
  backDepthMeta2: vec4f,
  backDepthAnchors0: vec4f,
  backDepthAnchors1: vec4f,
  // x: intensity, y: maskMode (0=full_frame,1=inside,2=outside,3=behind), z: maskRefZ, w: hasMask
  layerParams: vec4f,
  // x: lightningCueTime (< 0 uses periodic storm clock), y: backLightningCueTime, z: focusZ, w: backFocusZ
  lightningParams: vec4f,
  // x: anchorU, y: anchorV, z: hasAnchor (0/1), w: anchorZ (<= 0 uses sampled/fallback depth)
  layerAnchor: vec4f,
  // x: ptrU (0..1), y: ptrV (0..1), z: ptrActive (0..1), w: ptrMode (0=parallax, 1=light_probe, 2=focus)
  pointerParams: vec4f,
  // x: ptrParallaxX (-1..1), y: ptrParallaxY (-1..1), z: ptrDepthZ (m), w: reserved
  pointerExtra: vec4f,
};

struct LayerOut {
  over: vec4f,
  screen: vec3f,
  relight: vec3f,
  ambient: vec3f,
};

struct DepthParams {
  hasDepth: f32,
  depthStrength: f32,
  invMin: f32,
  invMax: f32,
  subjectZ: f32,
  rackStartZ: f32,
  fPxNorm: f32,
  parallaxScale: f32,
  zP10: f32,
  zP25: f32,
  zP50: f32,
  zP90: f32,
  warmAnchor: vec4f,
  skyDir: vec2f,
  subjectUv: vec2f,
  focusZ: f32,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var texSampler: sampler;
@group(0) @binding(2) var backTex: texture_2d<f32>;
@group(0) @binding(3) var frontTex: texture_2d<f32>;
@group(0) @binding(4) var backDepthTex: texture_2d<f32>;
@group(0) @binding(5) var frontDepthTex: texture_2d<f32>;
@group(0) @binding(6) var maskTex: texture_2d<f32>;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vs(@builtin(vertex_index) idx: u32) -> VSOut {
  var pts = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0)
  );
  let p = pts[idx];
  var out: VSOut;
  out.pos = vec4f(p, 0.0, 1.0);
  // Flip Y so uv.y = 0 is top, 1 is bottom (matching Canvas 2D coordinates).
  out.uv = vec2f(p.x * 0.5 + 0.5, 0.5 - p.y * 0.5);
  return out;
}

fn frontDepthParams() -> DepthParams {
  return DepthParams(
    u.depthMeta0.x, u.depthMeta0.y, u.depthMeta0.z, u.depthMeta0.w,
    u.depthMeta1.x, u.depthMeta1.y, u.depthMeta1.z, u.depthMeta1.w,
    u.depthMeta2.x, u.depthMeta2.y, u.depthMeta2.z, u.depthMeta2.w,
    u.depthAnchors0, u.depthAnchors1.xy, u.depthAnchors1.zw, u.lightningParams.z
  );
}

fn backDepthParams() -> DepthParams {
  return DepthParams(
    u.backDepthMeta0.x, u.backDepthMeta0.y, u.backDepthMeta0.z, u.backDepthMeta0.w,
    u.backDepthMeta1.x, u.backDepthMeta1.y, u.backDepthMeta1.z, u.backDepthMeta1.w,
    u.backDepthMeta2.x, u.backDepthMeta2.y, u.backDepthMeta2.z, u.backDepthMeta2.w,
    u.backDepthAnchors0, u.backDepthAnchors1.xy, u.backDepthAnchors1.zw, u.lightningParams.w
  );
}

fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
}

fn hash22(p: vec2f) -> vec2f {
  let n = vec2f(dot(p, vec2f(127.1, 311.7)), dot(p, vec2f(269.5, 183.3)));
  return fract(sin(n) * 43758.5453);
}

fn noise2(p: vec2f) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let s = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2f(1.0, 0.0));
  let c = hash21(i + vec2f(0.0, 1.0));
  let d = hash21(i + vec2f(1.0, 1.0));
  return mix(mix(a, b, s.x), mix(c, d, s.x), s.y);
}

fn fbm(p_in: vec2f) -> f32 {
  var p = p_in;
  var v = 0.0;
  var a = 0.5;
  let rot = mat2x2f(0.8, 0.6, -0.6, 0.8);
  for (var i: i32 = 0; i < 4; i++) {
    v += a * noise2(p);
    p = rot * p * 2.02 + vec2f(17.1, 31.7);
    a *= 0.5;
  }
  return v;
}

fn blendOver(dst: vec4f, srcRgb: vec3f, srcA: f32) -> vec4f {
  let a = clamp(srcA, 0.0, 1.0);
  let rgb = srcRgb * a + dst.rgb * (1.0 - a);
  let outA = a + dst.a * (1.0 - a);
  return vec4f(rgb, outA);
}

fn blendScreen(dst: vec4f, srcRgb: vec3f, srcA: f32) -> vec4f {
  let a = clamp(srcA, 0.0, 1.0);
  let rgb = dst.rgb + srcRgb * a * (1.0 - dst.rgb);
  let outA = a + dst.a * (1.0 - a);
  return vec4f(rgb, outA);
}

fn addScreen(scr: vec3f, srcRgb: vec3f, srcA: f32) -> vec3f {
  let a = clamp(srcA, 0.0, 1.0);
  return clamp(scr + srcRgb * a * (vec3f(1.0) - scr), vec3f(0.0), vec3f(1.0));
}

fn mirrorClampUv(rawUv: vec2f) -> vec2f {
  let r = abs(rawUv);
  let m = vec2f(1.0) - abs(vec2f(1.0) - clamp(r, vec2f(0.0), vec2f(1.999)));
  return clamp(m, vec2f(0.001), vec2f(0.999));
}

fn invSmooth(low: f32, high: f32, x: f32) -> f32 {
  return 1.0 - smoothstep(low, high, x);
}

// Exact integer tap decoder for 16-bit packed RG8 inverse depth + B sky mask (never hardware-linear filtered).
fn decodeDepthTap(depthTex: texture_2d<f32>, coord: vec2i, dims: vec2i, dp: DepthParams) -> vec2f {
  let c = clamp(coord, vec2i(0), dims - vec2i(1));
  let px = textureLoad(depthTex, c, 0);
  let rByte = round(px.r * 255.0);
  let gByte = round(px.g * 255.0);
  let q = rByte * 256.0 + gByte;
  let uNorm = clamp(q / 65535.0, 0.0, 1.0);
  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  let invZ = dp.invMin + uNorm * invSpan;
  return vec2f(invZ, px.b);
}

// Bilinearly interpolated depth sample -> (zMeters, invZ, uNorm, skyMask).
fn sampleDepthInfo(depthTex: texture_2d<f32>, uv: vec2f, dp: DepthParams) -> vec4f {
  let dims = vec2i(textureDimensions(depthTex));
  let fc = clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims) - vec2f(0.5);
  let i0 = vec2i(floor(fc));
  let f = fract(fc);
  let t00 = decodeDepthTap(depthTex, i0, dims, dp);
  let t10 = decodeDepthTap(depthTex, i0 + vec2i(1, 0), dims, dp);
  let t01 = decodeDepthTap(depthTex, i0 + vec2i(0, 1), dims, dp);
  let t11 = decodeDepthTap(depthTex, i0 + vec2i(1, 1), dims, dp);
  let m0 = mix(t00, t10, f.x);
  let m1 = mix(t01, t11, f.x);
  let res = mix(m0, m1, f.y);
  let invZ = res.x;
  let sky = res.y;
  let z = clamp(1.0 / max(invZ, 1e-4), 0.1, 150.0);
  let uNorm = clamp((invZ - dp.invMin) / max(1e-4, dp.invMax - dp.invMin), 0.0, 1.0);
  return vec4f(z, invZ, uNorm, sky);
}

// Fast single-tap depth lookup -> (zMeters, skyMask) for inner Vogel/ray-march loops.
fn decodeDepthFast(depthTex: texture_2d<f32>, uv: vec2f, dp: DepthParams) -> vec2f {
  let dims = vec2i(textureDimensions(depthTex));
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  let tap = decodeDepthTap(depthTex, c, dims, dp);
  let z = clamp(1.0 / max(tap.x, 1e-4), 0.1, 150.0);
  return vec2f(z, tap.y);
}

fn unprojectPos(uv: vec2f, z: f32, texSize: vec2f, fPxNorm: f32) -> vec3f {
  let maxDim = max(texSize.x, texSize.y);
  let fPx = max(16.0, fPxNorm * maxDim);
  let xy = (uv - vec2f(0.5)) * texSize * (z / fPx);
  return vec3f(xy, z);
}

fn interleavedGradientNoise(pixelPos: vec2f) -> f32 {
  return fract(52.9829189 * fract(dot(pixelPos, vec2f(0.06711056, 0.00583715))));
}

fn reconstructPosNormal(depthTex: texture_2d<f32>, uv: vec2f, texSize: vec2f, dp: DepthParams) -> vec3f {
  let dims = max(vec2f(16.0), texSize);
  let s1 = vec2f(1.8) / dims;
  let s2 = vec2f(4.2) / dims;
  let z0 = decodeDepthFast(depthTex, uv, dp).x;
  let zL = decodeDepthFast(depthTex, uv - vec2f(s1.x, 0.0), dp).x;
  let zR = decodeDepthFast(depthTex, uv + vec2f(s1.x, 0.0), dp).x;
  let zU = decodeDepthFast(depthTex, uv - vec2f(0.0, s1.y), dp).x;
  let zD = decodeDepthFast(depthTex, uv + vec2f(0.0, s1.y), dp).x;
  let p0 = unprojectPos(uv, z0, dims, dp.fPxNorm);
  let pL = unprojectPos(uv - vec2f(s1.x, 0.0), zL, dims, dp.fPxNorm);
  let pR = unprojectPos(uv + vec2f(s1.x, 0.0), zR, dims, dp.fPxNorm);
  let pU = unprojectPos(uv - vec2f(0.0, s1.y), zU, dims, dp.fPxNorm);
  let pD = unprojectPos(uv + vec2f(0.0, s1.y), zD, dims, dp.fPxNorm);
  let pX = select(p0 - pL, pR - p0, abs(zR - z0) < abs(z0 - zL));
  let pY = select(p0 - pU, pD - p0, abs(zD - z0) < abs(z0 - zU));
  let cN1 = cross(pY, pX);
  let l1 = length(cN1);
  var n1 = select(vec3f(0.0, 0.0, -1.0), cN1 / max(1e-5, l1), l1 > 1e-6);
  if (n1.z > 0.0) { n1 = -n1; }

  // Second wider ring smooths subtle depth-map quantization while rejecting depth-edge jumps.
  let zL2 = decodeDepthFast(depthTex, uv - vec2f(s2.x, 0.0), dp).x;
  let zR2 = decodeDepthFast(depthTex, uv + vec2f(s2.x, 0.0), dp).x;
  let zU2 = decodeDepthFast(depthTex, uv - vec2f(0.0, s2.y), dp).x;
  let zD2 = decodeDepthFast(depthTex, uv + vec2f(0.0, s2.y), dp).x;
  let pL2 = unprojectPos(uv - vec2f(s2.x, 0.0), zL2, dims, dp.fPxNorm);
  let pR2 = unprojectPos(uv + vec2f(s2.x, 0.0), zR2, dims, dp.fPxNorm);
  let pU2 = unprojectPos(uv - vec2f(0.0, s2.y), zU2, dims, dp.fPxNorm);
  let pD2 = unprojectPos(uv + vec2f(0.0, s2.y), zD2, dims, dp.fPxNorm);
  let pX2 = select(p0 - pL2, pR2 - p0, abs(zR2 - z0) < abs(z0 - zL2));
  let pY2 = select(p0 - pU2, pD2 - p0, abs(zD2 - z0) < abs(z0 - zU2));
  let cN2 = cross(pY2, pX2);
  let l2 = length(cN2);
  var n2 = select(n1, cN2 / max(1e-5, l2), l2 > 1e-6);
  if (n2.z > 0.0) { n2 = -n2; }
  let maxJump = max(max(abs(zR2 - z0), abs(zL2 - z0)), max(abs(zD2 - z0), abs(zU2 - z0))) / max(0.35, z0);
  let wideWeight = 0.55 * (1.0 - smoothstep(0.14, 0.42, maxJump));
  return normalize(mix(n1, n2, wideWeight));
}

// Subtle 4-tap local curvature ambient occlusion (never triggers on foreground/background silhouette cliffs).
fn computeDepthAO(depthTex: texture_2d<f32>, uv: vec2f, zCenter: f32, texSize: vec2f, dp: DepthParams) -> f32 {
  let stepUv = vec2f(4.0) / max(vec2f(64.0), texSize);
  var occ = 0.0;
  let offsets = array<vec2f, 4>(
    vec2f( stepUv.x,  stepUv.y), vec2f(-stepUv.x,  stepUv.y),
    vec2f( stepUv.x, -stepUv.y), vec2f(-stepUv.x, -stepUv.y)
  );
  // Keep range tight so only gentle local creases shade, never silhouette boundaries.
  let range = min(0.32, max(0.08, zCenter * 0.09));
  for (var i: i32 = 0; i < 4; i++) {
    let zTap = decodeDepthFast(depthTex, uv + offsets[i], dp).x;
    let delta = zCenter - zTap;
    if (delta > 0.015 && delta < range) {
      occ += smoothstep(0.015, range * 0.55, delta) * (1.0 - smoothstep(range * 0.60, range, delta));
    }
  }
  return 1.0 - clamp(occ * 0.08, 0.0, 0.14);
}

// 12-step IGN-jittered soft-penumbra shadow ray-march (smooth area-light falloff, zero blocky edge stepping).
fn sampleSoftShadow(
  depthTex: texture_2d<f32>,
  dTuv: vec2f,
  zScene: f32,
  lightTexUv: vec2f,
  lightZ: f32,
  dp: DepthParams,
  ign: f32
) -> f32 {
  var shadowSum = 0.0;
  var weightSum = 0.0;
  for (var s: i32 = 1; s <= 12; s++) {
    let frac = (f32(s) - 0.35 + ign * 0.65) / 12.6;
    let sUv = mix(dTuv, lightTexUv, frac);
    let zRay = mix(zScene, lightZ, frac);
    let zTap = decodeDepthFast(depthTex, sUv, dp).x;
    let bias = max(0.08, zTap * 0.065);
    let penumbra = max(0.30, zTap * (0.22 + 0.48 * frac));
    let blocked = smoothstep(bias, bias + penumbra, zRay - zTap);
    let w = 1.0 - 0.42 * frac;
    shadowSum += blocked * w;
    weightSum += w;
  }
  let avgOcc = shadowSum / max(0.001, weightSum);
  return 1.0 - clamp(avgOcc * 1.08, 0.0, 0.68);
}

// Map viewport UV into camera-transformed world UV (with subject-pivoted dolly framing, rotation, and subtle look-around overscan).
fn cameraUv(uv: vec2f, cam: vec4f, angleRad: f32, aspect: f32, dp: DepthParams) -> vec2f {
  let ds = select(0.0, dp.depthStrength * dp.parallaxScale, dp.hasDepth > 0.5);
  let ptrMag = clamp(length(u.pointerExtra.xy), 0.0, 1.0);
  let ptrZoom = 1.0 + 0.024 * ptrMag * ds;
  let s = max(0.5, cam.z * ptrZoom);
  let dollyFactor = clamp((cam.z - 1.0) / 0.08, 0.0, 1.0);
  let pivot = mix(vec2f(0.5), clamp(dp.subjectUv, vec2f(0.28), vec2f(0.72)), 0.38 * ds * dollyFactor);
  var rel = (uv - pivot) - cam.xy;
  if (abs(angleRad) > 0.0001) {
    let cs = cos(-angleRad);
    let sn = sin(-angleRad);
    let metric = vec2f(rel.x * aspect, rel.y);
    let rot = vec2f(metric.x * cs - metric.y * sn, metric.x * sn + metric.y * cs);
    rel = vec2f(rot.x / max(0.1, aspect), rot.y);
  }
  return pivot + rel / s;
}

// Compute object-fit: contain UV and inside-frame mask for a texture of size texSize inside resolution.
// Uses mirrored UV clamping inside a small overscan margin so transient shake/tilt/distortion never flashes black borders.
fn containUvRaw(uv: vec2f, res: vec2f, texSize: vec2f) -> vec3f {
  let stageAspect = res.x / max(1.0, res.y);
  let texAspect = texSize.x / max(1.0, texSize.y);
  var scale = vec2f(1.0, 1.0);
  if (texAspect > stageAspect) {
    scale.y = stageAspect / texAspect;
  } else {
    scale.x = texAspect / stageAspect;
  }
  let cuv = (uv - vec2f(0.5)) / scale + vec2f(0.5);
  let inside = select(0.0, 1.0, cuv.x >= 0.0 && cuv.x <= 1.0 && cuv.y >= 0.0 && cuv.y <= 1.0);
  return vec3f(cuv, inside);
}

fn containUv(uv: vec2f, res: vec2f, texSize: vec2f) -> vec3f {
  let raw = containUvRaw(uv, res, texSize);
  return vec3f(mirrorClampUv(raw.xy), raw.z);
}

// Normalized inverse depth in [0, 1] (0 = far/sky, 1 = nearest foreground).
fn sampleNormInvDepth(depthTex: texture_2d<f32>, uv: vec2f, dp: DepthParams) -> f32 {
  let z = decodeDepthFast(depthTex, uv, dp).x;
  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  return clamp((1.0 / max(z, 0.1) - dp.invMin) / invSpan, 0.0, 1.0);
}

// Front-to-back 16-step linear + 5-step binary-refinement heightfield ray-march for crisp, rigid 2.5D parallax
// with exact disocclusion cliff detection and clean-background sampling (eliminates dark outline lag & silhouette smear).
fn parallaxContainUv(
  camUv: vec2f,
  res: vec2f,
  texSize: vec2f,
  depthTex: texture_2d<f32>,
  dp: DepthParams,
  cam: vec4f
) -> vec3f {
  let rawBase = containUvRaw(camUv, res, texSize);
  let insideOverscan = select(0.0, 1.0, rawBase.x >= -0.055 && rawBase.x <= 1.055 && rawBase.y >= -0.055 && rawBase.y <= 1.055);
  let baseUv = mirrorClampUv(rawBase.xy);
  let strength = dp.depthStrength * dp.parallaxScale;
  if (dp.hasDepth <= 0.5 || strength <= 0.01 || insideOverscan <= 0.5) {
    return vec3f(baseUv, rawBase.z);
  }
  let ptrPan = u.pointerExtra.xy * 0.015;
  let panVec = -cam.xy * 0.54 + ptrPan;
  let dolly = cam.z - 1.0;
  let radial = (baseUv - dp.subjectUv) * (dolly * 0.28);
  var viewShift = (panVec - radial) * strength;
  let shiftLen = length(viewShift);
  if (shiftLen <= 0.0003) {
    return vec3f(baseUv, rawBase.z);
  }
  let maxShift = 0.0165 * strength;
  if (shiftLen > maxShift) {
    viewShift = viewShift * (maxShift / shiftLen);
  }
  let clampedLen = length(viewShift);

  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  let dPivot = clamp((1.0 / max(dp.subjectZ, 0.25) - dp.invMin) / invSpan, 0.08, 0.92);

  // March front-to-back from d = 1.0 (near) down to d = 0.0 (far).
  // Source UV at height d: uv(d) = baseUv + viewShift * (d - dPivot).
  var prevD = 1.0;
  var prevUv = mirrorClampUv(baseUv + viewShift * (1.0 - dPivot));
  var hit = sampleNormInvDepth(depthTex, prevUv, dp) >= prevD;
  var hiD = prevD;
  var loD = 0.0;

  if (!hit) {
    for (var s: i32 = 1; s <= 16; s++) {
      let curD = 1.0 - f32(s) / 16.0;
      let curUv = mirrorClampUv(baseUv + viewShift * (curD - dPivot));
      let curSurf = sampleNormInvDepth(depthTex, curUv, dp);
      if (curSurf >= curD) {
        hit = true;
        hiD = prevD;
        loD = curD;
        break;
      }
      prevD = curD;
      prevUv = curUv;
    }
  }

  var finalD = 0.0;
  if (hit) {
    var aD = hiD;
    var bD = loD;
    for (var r: i32 = 0; r < 5; r++) {
      let midD = 0.5 * (aD + bD);
      let midUv = mirrorClampUv(baseUv + viewShift * (midD - dPivot));
      let midSurf = sampleNormInvDepth(depthTex, midUv, dp);
      if (midSurf >= midD) {
        bD = midD;
      } else {
        aD = midD;
      }
    }
    finalD = 0.5 * (aD + bD);
  }
  let pUv = mirrorClampUv(baseUv + viewShift * (finalD - dPivot));

  // Detect disoccluded side-wall / silhouette-ramp hits (including smooth 2-5px Depth Pro 2 edge ramps).
  // Along +rayDir (toward higher d) lies the background side; along -rayDir lies the foreground plateau.
  let rayDir = viewShift / max(1e-6, clampedLen);
  let texel = vec2f(1.0) / max(vec2f(64.0), texSize);
  let texelStep = length(rayDir * texel);
  let probe1 = rayDir * max(texelStep * 3.5, clampedLen * 0.20);
  let probe2 = probe1 * 2.0;
  let dBg = min(
    sampleNormInvDepth(depthTex, mirrorClampUv(pUv + probe1), dp),
    sampleNormInvDepth(depthTex, mirrorClampUv(pUv + probe2), dp)
  );
  let dFg = max(
    sampleNormInvDepth(depthTex, mirrorClampUv(pUv - probe1), dp),
    sampleNormInvDepth(depthTex, mirrorClampUv(pUv - probe2), dp)
  );
  let cliffHeight = dFg - dBg;
  // Side-wall hit: true foreground-to-background drop AND ray intersected strictly between plateau and floor.
  if (cliffHeight > 0.09 && (dFg - finalD) > 0.024 && (finalD - dBg) > 0.020) {
    let stride = rayDir * max(texelStep * 2.2, clampedLen * 0.16);
    var cleanUv = mirrorClampUv(pUv + probe2);
    for (var k: i32 = 1; k <= 6; k++) {
      let testUv = mirrorClampUv(pUv + stride * f32(k));
      if (sampleNormInvDepth(depthTex, testUv, dp) <= dBg + 0.045) {
        cleanUv = testUv;
        break;
      }
    }
    // Step 2.5 texels past the anti-aliased outline ramp and gently flow along the clean background.
    let wallFrac = clamp((finalD - dBg) / max(0.12, cliffHeight), 0.0, 1.0);
    let flow = rayDir * texelStep * (2.6 + (1.0 - wallFrac) * 2.4);
    return vec3f(mirrorClampUv(cleanUv + flow), rawBase.z);
  }

  return vec3f(pUv, rawBase.z);
}

// Project a particle/fog plane at metric depth planeZ with true 3D camera + pointer parallax.
fn planeParallaxUv(worldUv: vec2f, cam: vec4f, planeZ: f32, dp: DepthParams) -> vec2f {
  let ptrShift = u.pointerExtra.xy;
  if (dp.hasDepth <= 0.5 || dp.depthStrength <= 0.01) {
    return worldUv + ptrShift * 0.014;
  }
  let invSpan = max(0.08, dp.invMax - dp.invMin);
  let invPivot = 1.0 / max(dp.subjectZ, 0.25);
  let invP = 1.0 / max(planeZ, 0.25);
  let relInv = clamp((invP - invPivot) / invSpan, -0.75, 1.35);
  let panVec = -cam.xy + ptrShift * 0.032;
  let dolly = cam.z - 1.0;
  let radial = (worldUv - dp.subjectUv) * (dolly * 0.45 * relInv);
  let shift = (panVec * 0.82 * relInv - radial) * dp.depthStrength * dp.parallaxScale;
  return worldUv + clamp(shift, vec2f(-0.14), vec2f(0.14));
}

// Compute out-of-focus bokeh expansion factor (1.0..1.75) for particles on planeZ relative to active focus depth.
fn planeBokehScale(planeZ: f32, dp: DepthParams) -> f32 {
  if (dp.hasDepth <= 0.5 || dp.depthStrength <= 0.01) {
    return 1.0;
  }
  let focusZ = select(dp.subjectZ, dp.focusZ, dp.focusZ > 0.0);
  let invSpan = max(0.10, (dp.invMax - dp.invMin) * 0.65);
  let coc = clamp(abs(1.0 / max(planeZ, 0.2) - 1.0 / max(focusZ, 0.2)) / invSpan, 0.0, 1.0);
  return 1.0 + coc * 0.72 * dp.depthStrength;
}

// Subtle interactive pointer wake / breeze deflection for airborne particles near the cursor.
fn pointerParticleWarp(uv: vec2f, aspect: f32, strength: f32) -> vec2f {
  if (u.pointerParams.z <= 0.01 || u.pointerParams.w > 1.5) {
    return uv;
  }
  let delta = (uv - u.pointerParams.xy) * vec2f(aspect, 1.0);
  let dist = length(delta);
  let influence = invSmooth(0.02, 0.24, dist) * u.pointerParams.z;
  if (influence <= 0.001) {
    return uv;
  }
  let dir = delta / max(0.02, dist);
  let swirl = vec2f(-dir.y, dir.x) * 0.35 + dir * 0.65;
  return uv - vec2f(swirl.x / max(0.1, aspect), swirl.y) * (influence * strength);
}

// Procedural upward-surface raindrop splash rings for wet rooftops, streets, and ledges.
fn rainSplashLayer(uv: vec2f, aspect: f32, t: f32) -> f32 {
  let p = vec2f(uv.x * aspect, uv.y) * 28.0;
  let cell = floor(p);
  let f = fract(p) - vec2f(0.5);
  let rnd = hash22(cell);
  if (rnd.x < 0.52) { return 0.0; }
  let cycle = fract(t * (1.8 + rnd.y * 1.4) + rnd.x * 7.13);
  let radius = 0.06 + cycle * 0.36;
  let ring = exp(-pow((length(f) - radius) / 0.055, 2.0));
  let fade = smoothstep(0.0, 0.12, cycle) * (1.0 - smoothstep(0.45, 1.0, cycle));
  return ring * fade * (0.55 + 0.45 * rnd.y);
}

fn particleVis(zScene: f32, planeZ: f32, dp: DepthParams) -> f32 {
  if (dp.hasDepth <= 0.5 || dp.depthStrength <= 0.01) {
    return 1.0;
  }
  let occ = smoothstep(planeZ * 0.68, planeZ * 1.12, zScene);
  return mix(1.0, occ, dp.depthStrength * 0.88);
}

fn rainLayer(uv: vec2f, t: f32, scale: vec2f, speed: f32, slantAmt: f32) -> f32 {
  let slant = vec2f(uv.x + uv.y * slantAmt, uv.y);
  let st = slant * scale + vec2f(0.0, -t * speed);
  let id = floor(st);
  let f = fract(st);
  let rnd = hash21(id);
  if (rnd < 0.58) { return 0.0; }
  let x = fract(rnd * 17.3) * 0.62 + 0.19;
  let yStart = fract(rnd * 31.7) * 0.30;
  let dx = abs(f.x - x);
  let streak = invSmooth(0.0, 0.044, dx)
    * smoothstep(yStart, yStart + 0.34, f.y)
    * invSmooth(yStart + 0.50, yStart + 0.60, f.y);
  return streak * (0.45 + 0.55 * rnd);
}

fn particleDots(uv: vec2f, aspect: f32, t: f32, grid: f32, speedY: f32, sway: f32, radius: f32, soft: f32) -> vec2f {
  let p = vec2f(uv.x * aspect, uv.y) * grid;
  var acc = 0.0;
  var tint = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dx: i32 = -1; dx <= 1; dx++) {
      let cell = floor(p + vec2f(0.0, -t * speedY)) + vec2f(f32(dx), f32(dy));
      let rnd = hash22(cell);
      if (rnd.x > 0.38) {
        let phase = rnd.y * 6.2831;
        let offset = vec2f(
          0.5 + sin(t * 0.9 + phase) * sway * 0.35,
          0.5 + (rnd.x - 0.5) * 0.55
        );
        let pos = cell + offset;
        let cur = p + vec2f(0.0, -t * speedY);
        let d = length(cur - pos);
        let r = radius * (0.55 + 0.45 * rnd.y);
        let alpha = invSmooth(r * 0.2, r * soft, d) * (0.45 + 0.55 * rnd.y);
        acc = max(acc, alpha);
        tint = max(tint, rnd.y * alpha);
      }
    }
  }
  return vec2f(acc, tint);
}

fn petalLayer(uv: vec2f, aspect: f32, t: f32, grid: f32, speedX: f32, speedY: f32, sizeScale: f32) -> vec4f {
  let wind = vec2f(-t * speedX, -t * speedY);
  let p = vec2f(uv.x * aspect + uv.y * 0.28, uv.y) * grid + wind;
  let baseCell = floor(p);
  var out = vec4f(0.0);
  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dx: i32 = -1; dx <= 1; dx++) {
      let cell = baseCell + vec2f(f32(dx), f32(dy));
      let rnd = hash22(cell);
      if (rnd.x > 0.48) {
        let phase = rnd.y * 6.2831;
        let sway = vec2f(
          sin(t * (1.1 + rnd.x * 0.7) + phase) * 0.34,
          cos(t * (0.85 + rnd.y * 0.5) + phase) * 0.22
        );
        let center = cell + vec2f(0.5) + sway;
        let rel = p - center;
        let ang = t * (1.4 + rnd.y * 1.9) + rnd.x * 6.2831;
        let cs = cos(ang);
        let sn = sin(ang);
        let q = vec2f(rel.x * cs - rel.y * sn, rel.x * sn + rel.y * cs);
        let tumble = 0.28 + 0.72 * abs(cos(t * (1.6 + rnd.x * 1.4) + phase));
        let shaped = vec2f(q.x * 1.05, (q.y - q.x * q.x * 0.35) / max(0.25, tumble) * 1.95);
        let d = length(shaped) / sizeScale;
        let petalA = invSmooth(0.11, 0.22, d) * (0.62 + 0.25 * rnd.y);
        if (petalA > 0.001) {
          let baseRgb = mix(vec3f(0.99, 0.75, 0.82), vec3f(0.96, 0.58, 0.40), rnd.y);
          let petalRgb = baseRgb * (0.82 + 0.22 * tumble);
          out = blendOver(out, petalRgb, petalA);
        }
      }
    }
  }
  return out;
}

fn fireflyLayer(uv: vec2f, aspect: f32, t: f32, grid: f32, radius: f32) -> vec4f {
  let p = vec2f(uv.x * aspect, uv.y) * grid + vec2f(0.0, t * 0.08);
  let baseCell = floor(p);
  var out = vec4f(0.0);
  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dx: i32 = -1; dx <= 1; dx++) {
      let cell = baseCell + vec2f(f32(dx), f32(dy));
      let rnd = hash22(cell);
      if (rnd.x > 0.46) {
        let phase = rnd.y * 6.2831;
        let drift = vec2f(
          sin(t * (0.55 + rnd.x * 0.45) + phase) * 0.42,
          cos(t * (0.48 + rnd.y * 0.40) + phase * 1.3) * 0.38
        );
        let center = cell + vec2f(0.5) + drift;
        let d = length(p - center);
        let pulse = 0.22 + 0.78 * pow(0.5 + 0.5 * sin(t * (1.7 + rnd.x * 2.1) + phase), 2.0);
        let r = radius * (0.7 + 0.45 * rnd.y);
        let core = invSmooth(0.0, r * 0.65, d) * pulse;
        let halo = invSmooth(0.0, r * 2.6, d) * pulse * 0.58;
        if (halo > 0.002) {
          let glowColor = mix(vec3f(0.68, 0.98, 0.42), vec3f(1.0, 0.92, 0.52), clamp(core * 1.35 + rnd.y * 0.3, 0.0, 1.0));
          out = blendScreen(out, glowColor, clamp(core + halo, 0.0, 0.95));
        }
      }
    }
  }
  return out;
}

fn lightningEnvelope(t: f32, shotSeed: f32, lightCueT: f32) -> vec2f {
  let boltX = select(0.52, 0.22 + fract(sin(shotSeed * 47.3) * 43758.5453) * 0.56, shotSeed > 0.0);
  if (lightCueT >= 0.0) {
    let primary = max(0.0, 1.0 - abs(lightCueT - 0.08) / 0.08) * 0.36;
    let echo = max(0.0, 1.0 - abs(lightCueT - 0.24) / 0.09) * 0.18;
    let tail = max(0.0, 1.0 - lightCueT / 0.55) * 0.08;
    return vec2f(max(max(primary, echo), tail), boltX);
  }
  let seedOffset = select(0.0, fract(sin(shotSeed * 91.7 + 13.3) * 43758.5453) * 4.5, shotSeed > 0.0);
  let phase = (t + seedOffset) % 7.0;
  let primary = max(0.0, 1.0 - abs(phase - 0.12) / 0.12) * 0.32;
  let echo = max(0.0, 1.0 - abs(phase - 0.30) / 0.08) * 0.14;
  return vec2f(max(primary, echo), boltX);
}

fn computeDistortion(sceneUv: vec2f, aspect: f32, t: f32, cueT: f32, lightCueT: f32, atmo: u32, light: u32, shake: f32, shotSeed: f32) -> vec3f {
  var offset = vec2f(0.0);
  var ca = shake * 0.0065;
  let auv = vec2f(sceneUv.x * aspect, sceneUv.y);

  if (atmo == 1u) {
    let r1 = rainLayer(sceneUv, t, vec2f(22.0 * aspect, 6.5), 4.8, 0.26);
    let r2 = rainLayer(sceneUv + vec2f(0.37, 0.19), t, vec2f(36.0 * aspect, 11.0), 3.5, 0.24);
    let ripple = (r1 * 0.7 + r2 * 0.4);
    offset += vec2f(-0.0025, 0.004) * ripple;
  } else if (atmo == 3u || atmo == 7u) {
    let n = fbm(auv * 3.5 + vec2f(t * 0.14, -t * 0.18)) - 0.5;
    offset += vec2f(n * 0.0018, n * 0.0012);
  } else if (atmo == 9u) {
    let wX = sin(sceneUv.y * 9.5 + t * 1.35) * 0.0032 + (fbm(auv * 2.8 + vec2f(t * 0.22, -t * 0.16)) - 0.5) * 0.0025;
    let wY = cos(sceneUv.x * 8.0 + t * 1.1) * 0.0024;
    offset += vec2f(wX, wY);
    ca = max(ca, 0.0014);
  }

  if (light == 1u) {
    let env = lightningEnvelope(t, shotSeed, lightCueT);
    ca = max(ca, env.x * 0.011);
  } else if (light == 2u) {
    let a = max(0.0, 1.0 - cueT / 0.45);
    ca = max(ca, a * 0.008);
  } else if (light == 5u) {
    let heatCenter = select(vec2f(0.5, 0.72), u.layerAnchor.xy, u.layerAnchor.z > 0.5);
    let heatProximity = invSmooth(0.0, 0.55, length((sceneUv - heatCenter) * vec2f(aspect * 0.85, 1.0)));
    let riseMask = smoothstep(-0.35, 0.25, heatCenter.y - sceneUv.y);
    let heatMask = max(heatProximity * (0.45 + 0.55 * riseMask), smoothstep(0.45, 1.0, sceneUv.y) * 0.35);
    let heat = (fbm(auv * 5.2 + vec2f(sin(t * 1.3) * 0.2, t * 0.95)) - 0.5) * heatMask;
    offset += vec2f(heat * 0.0024, heat * 0.0018);
  } else if (light == 8u) {
    let fromCenter = sceneUv - vec2f(0.5);
    let r = length(fromCenter);
    let wave = sin(t * 0.85 + r * 6.0) * smoothstep(0.18, 0.75, r) * 0.003;
    offset += fromCenter * wave;
    ca = max(ca, smoothstep(0.22, 0.8, r) * 0.0028);
  } else if (light == 9u) {
    let row = floor(sceneUv.y * 240.0);
    let glitch = (hash21(vec2f(row, floor(t * 18.0))) - 0.5) * 0.0012;
    offset.x += glitch;
    ca = max(ca, 0.0015);
  }

  return vec3f(offset, ca);
}

fn effectNeedsBloom(atmo: u32, light: u32, distCa: f32, cueT: f32) -> bool {
  return (light == 1u && distCa > 0.0) || (light == 2u && cueT < 0.45) ||
    light == 3u || light == 5u || light == 8u || light == 10u || atmo == 6u || atmo == 9u;
}

fn applyHighlightBloom(
  rgb_in: vec3f,
  blur: vec3f,
  t: f32,
  cueT: f32,
  lightCueT: f32,
  atmo: u32,
  light: u32,
  shotSeed: f32,
  weight: f32
) -> vec3f {
  var rgb = rgb_in;
  let w = clamp(weight, 0.0, 1.0);
  let luma = dot(blur, vec3f(0.299, 0.587, 0.114));
  let highlight = blur * smoothstep(0.42, 0.92, luma);
  if (light == 8u) {
    let pulse = 0.34 + sin(t * 0.55) * 0.06;
    rgb = mix(rgb, blur, 0.14 * w);
    rgb += highlight * vec3f(1.05, 0.88, 1.02) * (pulse * w);
  } else if (light == 3u) {
    let pulse = 0.24 + sin(t * 0.8) * 0.06;
    rgb += highlight * vec3f(1.08, 0.82, 0.52) * (pulse * w);
  } else if (light == 5u) {
    let wave = 0.5 + 0.3 * sin(t * 7.3) + 0.2 * sin(t * 13.1);
    rgb += highlight * vec3f(1.1, 0.72, 0.35) * ((0.12 + wave * 0.22) * w);
  } else if (light == 1u) {
    let env = lightningEnvelope(t, shotSeed, lightCueT);
    rgb += highlight * vec3f(0.85, 0.94, 1.15) * (env.x * 1.4 * w);
  } else if (light == 2u) {
    let a = max(0.0, 1.0 - cueT / 0.45);
    rgb += highlight * vec3f(1.0, 0.98, 0.95) * (a * 0.36 * w);
  } else if (light == 10u) {
    rgb += highlight * vec3f(1.05, 0.95, 0.78) * (0.22 * w);
  }
  if (atmo == 6u) {
    rgb += highlight * vec3f(1.05, 0.92, 0.68) * (0.18 * w);
  } else if (atmo == 9u) {
    rgb += highlight * vec3f(0.45, 0.92, 1.05) * (0.16 * w);
  }
  return rgb;
}

fn applyColorGrade(
  rgb_in: vec3f,
  uv: vec2f,
  res: vec2f,
  t: f32,
  atmo: u32,
  light: u32,
  weight: f32,
  zScene: f32,
  dp: DepthParams,
  hasDepth: bool
) -> vec3f {
  var rgb = rgb_in;
  let w = clamp(weight, 0.0, 1.0);
  if (atmo == 9u && hasDepth) {
    // Physical wavelength-selective underwater Beer-Lambert absorption: red attenuates fastest, blue penetrates farthest.
    let depthSpan = max(2.5, mix(dp.zP50, dp.zP90, 0.55) - dp.zP10);
    let optDepth = clamp(max(0.0, zScene - dp.zP10) / depthSpan, 0.0, 2.2);
    let transmittance = exp(-vec3f(0.55, 0.19, 0.07) * optDepth);
    let inscatter = vec3f(0.03, 0.26, 0.40) * (vec3f(1.0) - transmittance) * 0.55;
    rgb = mix(rgb, rgb * transmittance + inscatter, dp.depthStrength * 0.78 * w);
  }
  if (light == 4u) {
    // Cinematic moonlight Purkinje grade: gently cool & desaturate deep shadows while keeping highlights silvery.
    let luma = dot(rgb, vec3f(0.299, 0.587, 0.114));
    let desat = mix(rgb, vec3f(luma), (0.28 - 0.14 * smoothstep(0.45, 0.90, luma)) * w);
    let moonTint = mix(vec3f(0.10, 0.22, 0.44), vec3f(0.76, 0.88, 1.04), smoothstep(0.05, 0.92, luma));
    let shadowWeight = (0.24 - 0.10 * smoothstep(0.55, 0.95, luma)) * w;
    rgb = mix(desat, moonTint, shadowWeight);
  } else if (light == 7u) {
    let luma = dot(rgb, vec3f(0.299, 0.587, 0.114));
    let midWeight = 0.35 + 2.6 * luma * (1.0 - luma);
    let frame = floor(t * 24.0);
    let g = hash21(floor(uv * res * 0.5) + vec2f(frame * 13.7, frame * 7.3)) - 0.5;
    rgb = clamp(rgb + vec3f(g * 0.11 * midWeight * w), vec3f(0.0), vec3f(1.0));
  }
  return rgb;
}

// Interactive 3D surface-hugging cinema cursor light with albedo-preserving relighting and 12-step soft penumbra shadows.
fn applyCursorLight(
  rgb_in: vec3f,
  screenUv: vec2f,
  res: vec2f,
  texSize: vec2f,
  depthTex: texture_2d<f32>,
  dp: DepthParams,
  cam: vec4f,
  angleRad: f32
) -> vec3f {
  let probeAmt = clamp(u.pointerParams.z, 0.0, 1.0);
  if (probeAmt <= 0.01 || u.pointerParams.w < 0.5 || u.pointerParams.w > 1.5) {
    return rgb_in;
  }
  let aspect = res.x / max(1.0, res.y);
  let worldUv = cameraUv(screenUv, cam, angleRad, aspect, dp);
  let ptrUv = u.pointerParams.xy;
  let dist2D = length((screenUv - ptrUv) * vec2f(aspect, 1.0));
  let ds = select(0.0, dp.depthStrength, dp.hasDepth > 0.5);
  var rgb = rgb_in;

  if (ds > 0.01) {
    let dMap = parallaxContainUv(worldUv, res, texSize, depthTex, dp, cam);
    if (dMap.z > 0.5) {
      let dTuv = dMap.xy;
      let zScene = decodeDepthFast(depthTex, dTuv, dp).x;
      let pos = unprojectPos(dTuv, zScene, texSize, dp.fPxNorm);
      let normal = reconstructPosNormal(depthTex, dTuv, texSize, dp);
      let ao = computeDepthAO(depthTex, dTuv, zScene, texSize, dp);

      let ptrTexUv = containUv(cameraUv(ptrUv, cam, angleRad, aspect, dp), res, texSize).xy;
      let sampledPtrZ = decodeDepthFast(depthTex, ptrTexUv, dp).x;
      let rawPtrZ = select(sampledPtrZ, u.pointerExtra.z, u.pointerExtra.z > 0.08);
      // Hover slightly in front of the hovered surface so light washes across facing planes smoothly.
      let lightZ = max(0.28, rawPtrZ - max(0.26, rawPtrZ * 0.16));
      let lightPos = unprojectPos(ptrTexUv, lightZ, texSize, dp.fPxNorm);
      let toLight = lightPos - pos;
      let dist3D = max(0.20, length(toLight));
      let lDir = toLight / dist3D;
      let viewDir = normalize(-pos);
      let halfVec = normalize(lDir + viewDir);
      let ndotl = max(0.0, dot(normal, lDir));
      let spec = pow(max(0.0, dot(normal, halfVec)), 22.0) * 0.34;
      let falloff = exp(-dist3D / max(1.5, dp.zP50 * 0.62));
      let ign = interleavedGradientNoise(screenUv * res);
      let shadow = sampleSoftShadow(depthTex, dTuv, zScene, ptrTexUv, lightZ, dp, ign);

      let irradiance = (0.18 + 0.82 * ndotl) * falloff * shadow * ao;
      let rimLight = pow(clamp(1.0 - abs(normal.z), 0.0, 1.0), 2.3) * max(0.0, dot(normal, lDir) + 0.35) * falloff * shadow;
      // Rich cool-navy periphery falloff + warm tungsten albedo-preserving relighting + grazing silhouette rim.
      let ambientTint = mix(vec3f(0.68, 0.72, 0.80), vec3f(1.0), clamp(falloff * 1.45, 0.0, 1.0));
      let baseLit = rgb * mix(vec3f(1.0), ambientTint, probeAmt * ds * 0.65);
      let warmKey = vec3f(1.08, 0.90, 0.68);
      let relit = baseLit + (rgb + vec3f(0.05)) * warmKey * ((irradiance * 1.15 + rimLight * 0.45) * probeAmt * ds);
      let specCol = vec3f(1.0, 0.95, 0.85) * (spec * falloff * shadow * probeAmt * ds);
      let coreGlow = vec3f(1.0, 0.91, 0.74) * (invSmooth(0.0, 0.14, dist2D) * 0.14 * probeAmt);
      let combined = relit + specCol + coreGlow;
      let knee = 0.88;
      let softClip = min(combined, vec3f(knee)) + (vec3f(1.0) - vec3f(knee)) * tanh(max(vec3f(0.0), combined - vec3f(knee)) / (1.0 - knee));
      return clamp(max(baseLit, softClip), vec3f(0.0), vec3f(1.0));
    }
  }
  let fallbackGlow = invSmooth(0.0, 0.42, dist2D) * 0.22 * probeAmt;
  return clamp(rgb + vec3f(1.0, 0.90, 0.74) * fallbackGlow * (vec3f(1.0) - rgb), vec3f(0.0), vec3f(1.0));
}

// Sample a still texture with 2.5D relief parallax, 16-tap optical thin-lens bokeh, UV refraction, CA, bloom, and grading.
fn sampleScene(
  tex: texture_2d<f32>,
  depthTex: texture_2d<f32>,
  texSize: vec2f,
  uv: vec2f,
  res: vec2f,
  cam: vec4f,
  angleRad: f32,
  camBlur: f32,
  rackActive: f32,
  t: f32,
  cueT: f32,
  lightCueT: f32,
  atmo: u32,
  light: u32,
  shotSeed: f32,
  dp: DepthParams,
  applyGrading: bool
) -> vec4f {
  let aspect = res.x / max(1.0, res.y);
  let frameMask = containUvRaw(uv, res, texSize).z;
  let camUv = cameraUv(uv, cam, angleRad, aspect, dp);
  let dist = computeDistortion(camUv, aspect, t, cueT, lightCueT, atmo, light, cam.w, shotSeed);
  let warpedUv = camUv + dist.xy;
  let mapped = parallaxContainUv(warpedUv, res, texSize, depthTex, dp, cam);
  let tuv = mapped.xy;
  let inside = select(mapped.z, frameMask, cam.z >= 0.999);

  let radial = (uv - vec2f(0.5)) * dist.z;
  var rgb = textureSampleLevel(tex, texSampler, tuv, 0.0).rgb;
  if (dist.z > 0.0001) {
    rgb.r = textureSampleLevel(tex, texSampler, mirrorClampUv(tuv + radial), 0.0).r;
    rgb.b = textureSampleLevel(tex, texSampler, mirrorClampUv(tuv - radial), 0.0).b;
  }

  let hasDepth = dp.hasDepth > 0.5 && dp.depthStrength > 0.01;
  let zCenter = select(dp.subjectZ, decodeDepthFast(depthTex, tuv, dp).x, hasDepth && inside > 0.0);
  let dollyDofAmt = select(0.0, clamp((cam.z - 1.015) / 0.07, 0.0, 1.0) * 0.28, hasDepth);
  let opticalDof = hasDepth && (camBlur > 0.001 || rackActive > 0.5 || dp.focusZ > 0.0 || dollyDofAmt > 0.02);
  let needsBloom = applyGrading && effectNeedsBloom(atmo, light, dist.z, cueT);

  if ((needsBloom || camBlur > 0.001 || opticalDof) && inside > 0.0) {
    let texel = vec2f(1.0) / max(vec2f(64.0), res * 0.45);
    var vogel = array<vec2f, 16>(
      vec2f( 0.177,  0.000), vec2f(-0.226,  0.207), vec2f( 0.034, -0.394), vec2f( 0.295,  0.370),
      vec2f(-0.535, -0.091), vec2f( 0.489, -0.339), vec2f(-0.157,  0.623), vec2f(-0.369, -0.574),
      vec2f( 0.720,  0.126), vec2f(-0.665,  0.389), vec2f( 0.259, -0.766), vec2f( 0.418,  0.740),
      vec2f(-0.870, -0.170), vec2f( 0.790, -0.490), vec2f(-0.290,  0.900), vec2f(-0.520, -0.820)
    );
    var blur = vec3f(0.0);
    if (opticalDof) {
      let fullDof = camBlur > 0.001 || rackActive > 0.5 || dp.focusZ > 0.0;
      let blurAmt = clamp(camBlur, 0.0, 1.0);
      let zFocus = mix(select(dp.subjectZ, dp.focusZ, dp.focusZ > 0.0), dp.rackStartZ, blurAmt);
      let invC = 1.0 / max(zCenter, 0.1);
      let invF = 1.0 / max(zFocus, 0.1);
      let invSpread = max(0.08, (dp.invMax - dp.invMin) * 0.42);
      var coc = clamp(abs(invC - invF) / invSpread, 0.0, 1.0) * dp.depthStrength;
      if (!fullDof) {
        // Subtle cinema lens breathing on dolly push-in: only gently softens distant background behind subject.
        coc *= dollyDofAmt * smoothstep(dp.subjectZ * 1.15, max(dp.zP90, dp.subjectZ * 1.2), zCenter);
      }
      let dofRadius = texel * coc * mix(12.0, 20.5, blurAmt);
      let centerFocused = coc < 0.18;
      var dofSum = vec3f(0.0);
      var dofWeight = 0.0001;
      for (var i: i32 = 0; i < 16; i++) {
        let sUv = mirrorClampUv(tuv + vogel[i] * dofRadius);
        let tapRgb = textureSampleLevel(tex, texSampler, sUv, 0.0).rgb;
        let tapZ = decodeDepthFast(depthTex, sUv, dp).x;
        let tapCoc = clamp(abs(1.0 / max(tapZ, 0.1) - invF) / invSpread, 0.0, 1.0);
        let tapLuma = dot(tapRgb, vec3f(0.299, 0.587, 0.114));
        let bokehBoost = 1.0 + smoothstep(0.78, 0.99, tapLuma) * coc * 0.35;
        let depthW = select(0.25 + 0.75 * tapCoc, 0.06, centerFocused && tapZ > zCenter * 1.14);
        let w = depthW * bokehBoost;
        dofSum += tapRgb * w;
        dofWeight += w;
      }
      blur = dofSum / dofWeight;
      let dofMix = smoothstep(0.12, 0.48, coc) * select(0.55, 0.94, fullDof);
      rgb = mix(rgb, blur, dofMix);
    } else {
      let maxRadius = texel * (6.5 + camBlur * 16.5);
      for (var i: i32 = 0; i < 16; i++) {
        blur += textureSampleLevel(tex, texSampler, mirrorClampUv(tuv + vogel[i] * maxRadius), 0.0).rgb;
      }
      blur *= (1.0 / 16.0);
      if (camBlur > 0.001) {
        rgb = mix(rgb, blur, clamp(camBlur * 0.90, 0.0, 0.90));
      }
    }

    if (applyGrading) {
      rgb = applyHighlightBloom(rgb, blur, t, cueT, lightCueT, atmo, light, shotSeed, 1.0);
    }
  }

  if (inside > 0.0 && applyGrading) {
    rgb = applyColorGrade(rgb, uv, res, t, atmo, light, 1.0, zCenter, dp, hasDepth);
  }

  return vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)) * inside, inside);
}

// Render one shot's procedural atmosphere + lighting layer into separate occlusion-over and emissive-screen components.
fn renderLayer(
  screenUv: vec2f,
  res: vec2f,
  t: f32,
  cueT: f32,
  lightCueT: f32,
  atmo: u32,
  light: u32,
  cam: vec4f,
  angleRad: f32,
  shotSeed: f32,
  hasBaseTex: bool,
  depthTex: texture_2d<f32>,
  texSize: vec2f,
  dp: DepthParams,
  layerAnchor: vec4f,
  maskMode: f32,
  hasMask: bool
) -> LayerOut {
  let aspect = res.x / max(1.0, res.y);
  let worldUv = cameraUv(screenUv, cam, angleRad, aspect, dp);
  let wAuv = vec2f(worldUv.x * aspect, worldUv.y);
  var over = vec4f(0.0);
  var scr = vec3f(0.0);
  var relight = vec3f(0.0);
  var ambient = vec3f(1.0);

  let ds = select(0.0, dp.depthStrength, dp.hasDepth > 0.5);
  var zScene = dp.subjectZ;
  var skyScene = 0.0;
  var dTuv = vec2f(0.5);
  var dInside = 0.0;
  if (ds > 0.01 && (atmo > 0u || (light > 0u && light != 6u && light != 9u))) {
    let dMap = parallaxContainUv(worldUv, res, texSize, depthTex, dp, cam);
    dTuv = dMap.xy;
    dInside = dMap.z;
    if (dInside > 0.5) {
      let info = sampleDepthInfo(depthTex, dTuv, dp);
      zScene = info.x;
      skyScene = info.w;
    }
  }
  let useD = ds > 0.01 && dInside > 0.5;
  let zNear = max(0.25, dp.zP10 * 0.72);
  let zMid = max(zNear + 0.35, dp.subjectZ * 1.12);
  let zFar = max(zMid + 0.6, dp.zP90 * 0.90);
  let uvNear = planeParallaxUv(worldUv, cam, zNear, dp);
  let uvMid = planeParallaxUv(worldUv, cam, zMid, dp);
  let uvFar = planeParallaxUv(worldUv, cam, zFar, dp);
  let bokehNear = planeBokehScale(zNear, dp);
  let bokehMid = planeBokehScale(zMid, dp);
  let bokehFar = planeBokehScale(zFar, dp);
  let ign = interleavedGradientNoise(screenUv * res);

  // --- Atmosphere Pass ---
  if (atmo == 1u) { // Z-stratified 3-plane parallax rain + upward-surface splashes + Beer-Lambert rain mist
    let pNear = pointerParticleWarp(uvNear, aspect, 0.022);
    let pMid = pointerParticleWarp(uvMid, aspect, 0.012);
    let r1 = rainLayer(pNear, t, vec2f(20.0 * aspect, 6.2), 4.9, 0.27) * select(1.0, particleVis(zScene, zNear, dp), useD);
    let r2 = rainLayer(pMid + vec2f(0.37, 0.19), t, vec2f(36.0 * aspect, 11.0), 3.5, 0.24) * select(1.0, particleVis(zScene, zMid, dp), useD);
    let r3 = rainLayer(uvFar + vec2f(0.71, 0.43), t, vec2f(62.0 * aspect, 19.0), 2.3, 0.22) * select(1.0, particleVis(zScene, zFar, dp), useD);
    let rainA = clamp(r1 * 0.36 + r2 * 0.25 + r3 * 0.16, 0.0, 0.66);
    over = blendOver(over, vec3f(0.78, 0.88, 0.98), rainA);
    if (useD) {
      let n = reconstructPosNormal(depthTex, dTuv, texSize, dp);
      let upFace = smoothstep(0.42, 0.82, -n.y) * (1.0 - smoothstep(0.25, 0.75, skyScene));
      let distFade = exp(-max(0.0, zScene - dp.zP10) / max(4.0, dp.zP90 * 0.85));
      let splash = rainSplashLayer(dTuv, aspect, t) * upFace * distFade * ds;
      let wetRim = pow(1.0 - abs(n.z), 2.0) * upFace * 0.09 * distFade * ds;
      scr = addScreen(scr, vec3f(0.84, 0.92, 1.0), clamp(splash * 0.34 + wetRim, 0.0, 0.42));
    }
    let mistNoise = 0.85 + 0.3 * noise2(vec2f(uvFar.x * aspect * 3.0 + t * 0.25, uvFar.y * 4.0));
    let groundFog = select(1.0, 0.30 + 0.70 * (1.0 - exp(-1.6 * max(0.0, zScene - zNear) / max(2.5, zFar - zNear))), useD);
    let mist = (smoothstep(0.62, 1.0, screenUv.y) * 0.13 + select(0.0, groundFog * 0.08 * (1.0 - skyScene * 0.65), useD)) * mistNoise * groundFog;
    over = blendOver(over, vec3f(0.72, 0.81, 0.90), clamp(mist, 0.0, 0.26));
  } else if (atmo == 2u) { // Z-stratified 3-plane parallax snow with optical DoF bokeh
    let pNear = pointerParticleWarp(uvNear, aspect, 0.032);
    let pMid = pointerParticleWarp(uvMid, aspect, 0.016);
    let s0 = particleDots(pNear + vec2f(0.19, 0.71), aspect, t, 6.5, 0.76, 0.75, 0.19 * bokehNear, 2.5 + 0.55 * (bokehNear - 1.0));
    let s1 = particleDots(pMid, aspect, t, 11.0, 0.54, 0.55, 0.15 * bokehMid, 2.2);
    let s2 = particleDots(uvFar + vec2f(0.41, 0.23), aspect, t, 18.0, 0.34, 0.4, 0.11 * bokehFar, 2.0);
    let v0 = select(1.0, particleVis(zScene, zNear, dp), useD);
    let v1 = select(1.0, particleVis(zScene, zMid, dp), useD);
    let v2 = select(1.0, particleVis(zScene, zFar, dp), useD);
    let snowA = clamp(s0.x * 0.42 * v0 + s1.x * 0.72 * v1 + s2.x * 0.44 * v2, 0.0, 0.90);
    over = blendOver(over, vec3f(0.95, 0.98, 1.0), snowA);
  } else if (atmo == 3u) { // Multi-strata 3D parallax Beer-Lambert volumetric fog + ground-hugging height falloff
    let midAuv = vec2f(uvMid.x * aspect, uvMid.y);
    let farAuv = vec2f(uvFar.x * aspect, uvFar.y);
    let n1 = fbm(midAuv * 2.1 + vec2f(t * 0.065, sin(t * 0.12) * 0.05));
    let n2 = fbm(farAuv * 3.4 + vec2f(-t * 0.042, 2.4 + cos(t * 0.09) * 0.04));
    let fogMask = smoothstep(0.20, 0.95, worldUv.y);
    let legacyDensity = smoothstep(0.32, 0.82, n1 * 0.62 + n2 * 0.38) * fogMask * 0.42;
    var density = legacyDensity;
    var fogCol = vec3f(0.84, 0.90, 0.93);
    if (useD) {
      let zStart = max(0.25, dp.subjectZ * 0.52);
      let depthSpan = max(2.0, dp.zP90 - zStart);
      let beer = 1.0 - exp(-2.35 * max(0.0, zScene - zStart) / depthSpan);
      let skyAtten = mix(1.0, 0.26, smoothstep(0.35, 0.9, skyScene));
      let heightHug = 0.28 + 0.72 * smoothstep(0.08, 0.92, worldUv.y);
      let strata = mix(n1, n2, smoothstep(zMid, zFar, zScene));
      let volumetric = smoothstep(0.20, 0.78, strata * 0.72 + n1 * 0.28) * heightHug * beer * skyAtten * 0.64;
      density = mix(legacyDensity, volumetric, ds);
      // Warm scatter tint near scene warm practical light source.
      let warmNear = invSmooth(0.0, 0.65, length((worldUv - dp.warmAnchor.xy) * vec2f(aspect, 1.0))) * dp.warmAnchor.w;
      fogCol = mix(vec3f(0.80, 0.88, 0.94), vec3f(0.96, 0.88, 0.76), clamp(warmNear * 0.45, 0.0, 0.45));
    }
    over = blendOver(over, fogCol, density);
  } else if (atmo == 4u) { // Z-stratified 3D parallax floating dust with optical bokeh
    let pNear = pointerParticleWarp(uvNear, aspect, 0.028);
    let d1 = particleDots(pNear, aspect, t, 9.5, -0.14, 0.65, 0.11 * bokehNear, 2.3 + 0.4 * (bokehNear - 1.0));
    let d2 = particleDots(uvFar + vec2f(0.29, 0.53), aspect, t, 14.5, -0.10, 0.50, 0.08 * bokehFar, 2.1);
    let vis1 = select(1.0, particleVis(zScene, zNear, dp), useD);
    let vis2 = select(1.0, particleVis(zScene, zFar, dp), useD);
    let keyCatch = select(1.0, 0.75 + 0.45 * invSmooth(0.0, 0.85, length((worldUv - dp.skyDir) * vec2f(aspect, 1.0))), useD);
    scr = addScreen(scr, vec3f(1.0, 0.91, 0.72), clamp((d1.x * 0.42 * vis1 + d2.x * 0.30 * vis2) * keyCatch, 0.0, 0.64));
  } else if (atmo == 5u) { // Z-occluded 3D parallax glowing embers
    let pNear = pointerParticleWarp(uvNear, aspect, 0.026);
    let pMid = pointerParticleWarp(uvMid, aspect, 0.014);
    let e1 = particleDots(pNear, aspect, t, 10.5, -0.85, 0.75, 0.15 * bokehNear, 2.6);
    let e2 = particleDots(pMid + vec2f(0.31, 0.17), aspect, t, 16.0, -0.62, 0.6, 0.11 * bokehMid, 2.4);
    let vis1 = select(1.0, particleVis(zScene, zNear, dp), useD);
    let vis2 = select(1.0, particleVis(zScene, zMid, dp), useD);
    let flicker = 0.72 + 0.28 * sin(t * 9.5 + (e1.y + e2.y) * 12.0);
    let emberA = clamp((e1.x * 0.92 * vis1 + e2.x * 0.62 * vis2) * flicker, 0.0, 1.0);
    let emberRgb = mix(vec3f(1.0, 0.36, 0.09), vec3f(1.0, 0.86, 0.40), clamp(e1.y + e2.y, 0.0, 1.0));
    scr = addScreen(scr, emberRgb, emberA);
  } else if (atmo == 6u) { // 16-step IGN-jittered + SAM-occluded volumetric sunbeams + sunlit dust motes
    let autoOrigin = select(vec2f(0.24, 0.05), dp.skyDir, useD);
    let skyOrigin = select(autoOrigin, layerAnchor.xy, layerAnchor.z > 0.5);
    let sunPos = vec2f(skyOrigin.x * aspect, skyOrigin.y - select(0.10, 0.04, layerAnchor.z > 0.5));
    let delta = wAuv - sunPos;
    let dist = length(delta);
    let angle = atan2(delta.y, delta.x);
    let r1 = fbm(vec2f(angle * 7.5 + sin(t * 0.16) * 0.22, dist * 1.15 - t * 0.04));
    let r2 = fbm(vec2f(angle * 14.5 - t * 0.06, dist * 1.9 - t * 0.05));
    // Henyey-Greenstein-inspired forward scattering phase stronger near the aperture axis.
    let phase = 0.55 + 0.45 * invSmooth(0.0, 1.15, dist / max(0.8, aspect * 0.85));
    let cone = smoothstep(0.06, 0.48, max(0.24, sin(angle))) * invSmooth(0.04, 1.85, dist / max(1.0, aspect * 0.85));
    let baseShafts = (smoothstep(0.36, 0.82, r1) * 0.72 + smoothstep(0.44, 0.88, r2) * 0.36) * cone * phase;
    var shafts = baseShafts;
    var rayTrans = 1.0;
    if (useD) {
      var occAccum = 0.0;
      let startTexUv = containUv(skyOrigin, res, texSize).xy;
      let zFarMid = mix(dp.zP50, dp.zP90, 0.5);
      let skyThresh = max(zFarMid * 0.92, dp.subjectZ * 1.22);
      let samCastShadow = hasMask && maskMode >= 1.5;
      for (var s: i32 = 1; s <= 16; s++) {
        let frac = (f32(s) - 0.5 + ign * 0.85) / 16.5;
        let rayUv = mix(dTuv, startTexUv, frac);
        let rayTap = decodeDepthFast(depthTex, rayUv, dp);
        let rayZ = rayTap.x;
        let raySky = rayTap.y;
        var passOpen = max(raySky, smoothstep(skyThresh * 0.62, skyThresh * 1.12, rayZ));
        if (samCastShadow) {
          let mOcc = textureSampleLevel(maskTex, texSampler, rayUv, 0.0).a;
          passOpen *= (1.0 - mOcc * 0.88);
        }
        occAccum += passOpen;
      }
      rayTrans = occAccum / 16.0;
      let depthMix = smoothstep(dp.zP10 * 0.72, zFarMid, zScene) * (0.30 + 0.70 * rayTrans);
      shafts = baseShafts * mix(1.0, depthMix, ds * 0.88);
    }
    let moteSample = particleDots(uvMid, aspect, t * 0.85, 13.0, -0.06, 0.55, 0.075, 2.2);
    let sunlitMotes = moteSample.x * clamp(shafts * 2.2 * rayTrans, 0.0, 1.0) * 0.32;
    let sourceGlow = invSmooth(0.0, 0.92 * aspect, dist) * 0.14;
    scr = addScreen(scr, vec3f(1.0, 0.92, 0.74), clamp(shafts * 0.40 + sourceGlow + sunlitMotes, 0.0, 0.62));
  } else if (atmo == 7u) { // Multi-strata curl-warped 3D parallax smoke plumes
    let midAuv = vec2f(uvMid.x * aspect, uvMid.y);
    let farAuv = vec2f(uvFar.x * aspect, uvFar.y);
    let warp = vec2f(fbm(midAuv * 2.2 + vec2f(0.0, t * 0.12)) - 0.5, fbm(midAuv * 2.2 + vec2f(4.1, t * 0.14)) - 0.5) * 0.35;
    let s1 = fbm((midAuv + warp) * 2.6 + vec2f(sin(t * 0.25) * 0.15, t * 0.18));
    let s2 = fbm((farAuv - warp * 0.5) * 4.5 + vec2f(-t * 0.08, t * 0.26));
    let legacyDensity = smoothstep(0.38, 0.86, s1 * 0.6 + s2 * 0.4) * smoothstep(0.0, 0.85, worldUv.y) * 0.38;
    var density = legacyDensity;
    var smokeCol = vec3f(0.46, 0.49, 0.54);
    if (useD) {
      let zStart = max(0.3, dp.subjectZ * 0.62);
      let beer = 1.0 - exp(-1.85 * max(0.0, zScene - zStart) / max(2.5, dp.zP90 - zStart));
      let midPlume = exp(-abs(zScene - dp.subjectZ * 1.35) / max(1.5, dp.subjectZ)) * 0.38;
      let vol = smoothstep(0.28, 0.82, s1 * 0.6 + s2 * 0.4) * smoothstep(0.0, 0.88, worldUv.y) * clamp(beer + midPlume, 0.0, 1.0) * 0.52;
      density = mix(legacyDensity, vol, ds);
      let warmScatter = invSmooth(0.0, 0.58, length((worldUv - dp.warmAnchor.xy) * vec2f(aspect, 1.0))) * dp.warmAnchor.w;
      smokeCol = mix(smokeCol, vec3f(0.78, 0.56, 0.38), clamp(warmScatter * 0.55, 0.0, 0.55));
    }
    over = blendOver(over, smokeCol, density);
  } else if (atmo == 8u) { // Z-stratified 3D parallax tumbling petals with DoF bokeh
    let pMidUv = pointerParticleWarp(uvMid, aspect, 0.018);
    let pNearUv = pointerParticleWarp(uvNear, aspect, 0.036);
    let pMid = petalLayer(pMidUv, aspect, t, 8.2, 0.34, 0.42, 1.0 * (0.9 + 0.1 * bokehMid));
    let pNear = petalLayer(pNearUv + vec2f(0.37, 0.21), aspect, t, 5.4, 0.46, 0.56, 1.18 * (0.88 + 0.16 * bokehNear));
    let visMid = select(1.0, particleVis(zScene, zMid, dp), useD);
    let visNear = select(1.0, particleVis(zScene, zNear, dp), useD);
    over = blendOver(over, pMid.rgb, pMid.a * visMid);
    over = blendOver(over, pNear.rgb, pNear.a * visNear);
  } else if (atmo == 9u) { // 3D world-space RGB-dispersed caustics + depth-parallax bubbles
    var causticUv = wAuv * 3.8;
    var causticWeight = invSmooth(0.05, 0.92, worldUv.y) * 0.28;
    if (useD) {
      let pos = unprojectPos(dTuv, zScene, texSize, dp.fPxNorm);
      let n = reconstructPosNormal(depthTex, dTuv, texSize, dp);
      let upMask = mix(0.28, 1.0, clamp(-n.y, 0.0, 1.0));
      let shallowFade = exp(-max(0.0, zScene - dp.zP10) / max(4.0, dp.zP90 * 0.9));
      causticUv = mix(causticUv, vec2f(pos.x, pos.z * 0.65) * (1.8 / max(1.0, dp.zP50 * 0.35)), ds * 0.55);
      causticWeight *= mix(1.0, upMask * (0.42 + 0.85 * shallowFade), ds);
      let absT = 1.0 - exp(-0.92 * max(0.0, zScene - dp.zP10) / max(3.0, mix(dp.zP50, dp.zP90, 0.5)));
      over = blendOver(over, vec3f(0.03, 0.28, 0.44), absT * ds * 0.36);
    }
    let c1R = fbm(causticUv + vec2f(t * 0.16 + 0.06, -t * 0.11));
    let c2R = fbm(causticUv * 1.1 + vec2f(-t * 0.14 + 0.06, t * 0.18));
    let c1G = fbm(causticUv + vec2f(t * 0.16, -t * 0.11));
    let c2G = fbm(causticUv * 1.1 + vec2f(-t * 0.14, t * 0.18));
    let c1B = fbm(causticUv + vec2f(t * 0.16 - 0.06, -t * 0.11));
    let c2B = fbm(causticUv * 1.1 + vec2f(-t * 0.14 - 0.06, t * 0.18));
    let ridgeRgb = vec3f(
      pow(clamp(1.0 - abs(c1R - c2R) * 2.6, 0.0, 1.0), 3.0),
      pow(clamp(1.0 - abs(c1G - c2G) * 2.6, 0.0, 1.0), 3.0),
      pow(clamp(1.0 - abs(c1B - c2B) * 2.6, 0.0, 1.0), 3.0)
    );
    let causticCol = ridgeRgb * vec3f(0.45, 0.92, 1.05);
    scr = addScreen(scr, causticCol, causticWeight);
    let b1 = particleDots(pointerParticleWarp(uvNear, aspect, 0.025), aspect, t, 10.0, -0.58, 0.72, 0.14 * bokehNear, 1.85);
    let b2 = particleDots(uvMid + vec2f(0.33, 0.27), aspect, t, 16.5, -0.42, 0.55, 0.10 * bokehMid, 1.75);
    let vis1 = select(1.0, particleVis(zScene, zNear, dp), useD);
    let vis2 = select(1.0, particleVis(zScene, zMid, dp), useD);
    let bubbleA = clamp(b1.x * 0.68 * vis1 + b2.x * 0.46 * vis2, 0.0, 0.84);
    scr = addScreen(scr, vec3f(0.80, 0.96, 1.0), bubbleA);
  } else if (atmo == 10u) { // Z-stratified 3D parallax fireflies with gentle cursor glow boost
    let f1 = fireflyLayer(uvNear, aspect, t, 6.2, 0.16 * (0.85 + 0.18 * bokehNear));
    let f2 = fireflyLayer(uvMid + vec2f(0.43, 0.29), aspect, t * 0.85, 9.5, 0.12);
    let vis1 = select(1.0, particleVis(zScene, zNear, dp), useD);
    let vis2 = select(1.0, particleVis(zScene, zMid, dp), useD);
    let ptrBoost = 1.0 + select(0.0, invSmooth(0.0, 0.28, length((screenUv - u.pointerParams.xy) * vec2f(aspect, 1.0))) * 0.45 * u.pointerParams.z, u.pointerParams.z > 0.01);
    scr = addScreen(scr, f2.rgb, clamp(f2.a * vis2 * ptrBoost, 0.0, 0.95));
    scr = addScreen(scr, f1.rgb, clamp(f1.a * vis1 * ptrBoost, 0.0, 0.95));
  }

  // --- Lighting & Framing Pass ---
  if (light == 1u) { // Sky-masked storm lightning + directional 3D bolt albedo relighting & electric Fresnel rim
    let env = lightningEnvelope(t, shotSeed, lightCueT);
    let a = env.x;
    let boltX = env.y;
    let autoSky = select(vec2f(boltX, 0.16), vec2f(mix(boltX, dp.skyDir.x, 0.45), dp.skyDir.y), useD);
    let skyAnchor = select(autoSky, layerAnchor.xy, layerAnchor.z > 0.5);
    let skyDist = length((worldUv - skyAnchor) * vec2f(aspect * 0.75, 1.0));
    let cloudMod = 0.72 + 0.38 * fbm(wAuv * 3.2 + vec2f(shotSeed * 1.7, 0.0));
    var lightA = clamp(a + invSmooth(0.0, 1.15, skyDist) * a * 0.85 * cloudMod, 0.0, 0.62);
    if (useD && a > 0.002) {
      let pos = unprojectPos(dTuv, zScene, texSize, dp.fPxNorm);
      let n = reconstructPosNormal(depthTex, dTuv, texSize, dp);
      let boltTexUv = containUv(skyAnchor, res, texSize).xy;
      let boltPos = unprojectPos(boltTexUv, max(dp.zP90, dp.subjectZ * 2.2), texSize, dp.fPxNorm);
      let lDir = normalize(boltPos - pos);
      let dirLit = max(0.0, dot(n, lDir));
      let fresnel = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.4);
      let topRim = clamp(-n.y, 0.0, 1.0) * 0.55 + fresnel * 0.55 + dirLit * 0.65;
      let skyBoost = mix(0.32, 1.35, max(skyScene, smoothstep(dp.subjectZ, max(dp.zP90, dp.subjectZ + 0.001), zScene)));
      // Albedo-preserving electric exposure flash on surfaces facing the bolt.
      relight += vec3f(0.84, 0.92, 1.12) * (a * (0.45 + 1.15 * dirLit + 0.65 * fresnel) * ds);
      lightA = clamp(lightA * mix(1.0, skyBoost + topRim * 0.35, ds), 0.0, 0.74);
    }
    scr = addScreen(scr, vec3f(0.86, 0.93, 1.0), lightA);
  } else if (light == 2u) { // Flash: inverse-square camera strobe exposure boost + clean highlight bloom
    let pulse = pow(max(0.0, 1.0 - cueT / 0.45), 1.35);
    let baseA = pulse * 0.35;
    var falloff = 1.0;
    if (useD && baseA > 0.001) {
      let refZ = max(0.5, dp.subjectZ);
      let ratio = refZ / max(0.4, zScene);
      let n = reconstructPosNormal(depthTex, dTuv, texSize, dp);
      let frontFacing = 0.60 + 0.40 * clamp(-n.z, 0.0, 1.0);
      falloff = mix(1.0, clamp((0.28 + 0.92 * ratio * ratio) * frontFacing, 0.22, 1.55), ds);
      relight += vec3f(0.96, 0.97, 1.0) * (pulse * 0.72 * falloff * ds);
    }
    scr = addScreen(scr, vec3f(0.95, 0.97, 1.0), clamp(baseA * falloff * 0.85, 0.0, 0.54));
  } else if (light == 3u || light == 5u) { // warm_glow / flicker: cinema albedo relighting + 12-step soft penumbra shadows + color-temp shift
    let isFlicker = light == 5u;
    let flameWave = 0.50 + 0.24 * sin(t * 6.7) + 0.16 * sin(t * 11.3 + 1.4) + 0.10 * sin(t * 19.1 + 0.5);
    let baseAmp = select(0.115 + sin(t * 0.75) * 0.028, 0.045 + flameWave * 0.09, isFlicker);
    let legacyCenter = select(
      vec2f(0.5 + sin(t * 0.22) * 0.05, 0.42 + cos(t * 0.18) * 0.035),
      vec2f(0.5 + sin(t * 5.3) * 0.018, 0.62 + cos(t * 7.1) * 0.01),
      isFlicker
    );
    let hasCustomAnchor = layerAnchor.z > 0.5;
    var center = select(legacyCenter, layerAnchor.xy, hasCustomAnchor);
    let haloDist = length((worldUv - center) * vec2f(aspect, 1.0));
    var haloContrib = invSmooth(0.0, select(0.90, 0.82, isFlicker), haloDist) * baseAmp * select(1.25, 1.35, isFlicker);
    var specContrib = 0.0;
    // Organic flame shifts from deep amber on dips to bright golden-yellow on flare peaks.
    let warmTint = select(
      vec3f(1.0, 0.76, 0.44),
      mix(vec3f(1.0, 0.48, 0.16), vec3f(1.0, 0.82, 0.44), clamp(flameWave, 0.0, 1.0)),
      isFlicker
    );
    if (useD) {
      if (!hasCustomAnchor) {
        center = mix(legacyCenter, dp.warmAnchor.xy, dp.warmAnchor.w * ds);
      }
      let pos = unprojectPos(dTuv, zScene, texSize, dp.fPxNorm);
      let normal = reconstructPosNormal(depthTex, dTuv, texSize, dp);
      let ao = computeDepthAO(depthTex, dTuv, zScene, texSize, dp);
      let lightTexUv = containUv(center, res, texSize).xy;
      let anchorZ = select(
        dp.warmAnchor.z,
        select(decodeDepthFast(depthTex, lightTexUv, dp).x, layerAnchor.w, layerAnchor.w > 0.05),
        hasCustomAnchor
      );
      let lightZ = max(0.24, anchorZ - select(0.14, 0.20, hasCustomAnchor));
      let lightPos = unprojectPos(lightTexUv, lightZ, texSize, dp.fPxNorm);
      let toLight = lightPos - pos;
      let dist3D = max(0.22, length(toLight));
      let lDir = toLight / dist3D;
      let viewDir = normalize(-pos);
      let halfVec = normalize(lDir + viewDir);
      let ndotl = max(0.0, dot(normal, lDir));
      let wrapDiffuse = max(0.0, (dot(normal, lDir) + 0.35) / 1.35);
      let blinn = pow(max(0.0, dot(normal, halfVec)), 20.0) * 0.28;
      let distFalloff = exp(-dist3D / max(2.1, dp.zP50 * 0.82));
      let shadow = sampleSoftShadow(depthTex, dTuv, zScene, lightTexUv, lightZ, dp, ign);
      let anchorWeight = select(dp.warmAnchor.w, 0.95, hasCustomAnchor);
      let keyEnergy = (0.20 + 0.80 * wrapDiffuse) * distFalloff * shadow * ao * baseAmp * (2.6 + 1.4 * anchorWeight);
      let rimCatch = pow(clamp(1.0 - abs(normal.z), 0.0, 1.0), 2.3) * max(0.0, dot(normal, lDir) + 0.35) * distFalloff * shadow;
      // Albedo-preserving 3D warm relighting + grazing warm rim + subtle cool-fill shadow contrast.
      relight += warmTint * ((keyEnergy + rimCatch * baseAmp * 1.45) * ds);
      let coolFill = mix(vec3f(0.89, 0.92, 0.98), vec3f(1.0), clamp(distFalloff * 1.45 + 0.15, 0.0, 1.0));
      ambient *= mix(vec3f(1.0), coolFill, ds * 0.42);
      let nearHalo = invSmooth(0.0, 0.56, length((worldUv - center) * vec2f(aspect, 1.0))) * baseAmp * (0.95 + 0.65 * anchorWeight);
      let bounceGlow = (0.25 + 0.75 * ndotl) * distFalloff * shadow * baseAmp * 0.92;
      haloContrib = mix(haloContrib, clamp(nearHalo * 0.55 + bounceGlow * 0.72, 0.0, 0.36), ds);
      specContrib = blinn * distFalloff * shadow * baseAmp * 1.45 * ds;
    }
    scr = addScreen(scr, warmTint, haloContrib);
    if (specContrib > 0.002) {
      scr = addScreen(scr, vec3f(1.0, 0.92, 0.74), clamp(specContrib, 0.0, 0.24));
    }
  } else if (light == 4u) { // cold_tint: nocturnal moonlight + directional silver rim from skyDir + atmospheric depth blue
    let pulse = 0.085 + sin(t * 0.45) * 0.015;
    let edge = smoothstep(0.15, 1.05, length(screenUv - vec2f(0.5, 0.4)));
    var strength = select(mix(0.35, 1.0, edge) * 1.25, edge * 0.55, hasBaseTex);
    if (useD) {
      let farGain = mix(0.75, 1.55, smoothstep(dp.subjectZ * 0.8, max(dp.zP90, dp.subjectZ * 0.8 + 0.001), zScene));
      strength *= mix(1.0, farGain, ds * 0.62);
      let n = reconstructPosNormal(depthTex, dTuv, texSize, dp);
      let skyDirVec = normalize(vec3f((dp.skyDir.x - 0.5) * 1.6, -(0.65 - dp.skyDir.y), 0.75));
      let moonDiff = max(0.0, dot(n, skyDirVec));
      let moonRim = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.3) * clamp(-n.y * 0.65 + 0.45, 0.0, 1.0);
      // Cool silver-blue moonlight rim on upward/facing 3D planes + deep nocturnal shadow balance.
      ambient *= mix(vec3f(1.0), vec3f(0.86, 0.91, 1.03), ds * 0.32);
      relight += vec3f(0.55, 0.76, 1.05) * ((moonDiff * 0.16 + moonRim * 0.28) * ds);
      scr = addScreen(scr, vec3f(0.68, 0.84, 1.0), clamp(moonRim * 0.14 * ds, 0.0, 0.18));
    }
    over = blendOver(over, vec3f(0.18, 0.36, 0.68), strength * pulse);
  } else if (light == 6u) { // vignette: smooth cinema anamorphic lens falloff
    let d = length((screenUv - 0.5) * vec2f(1.12, 1.0));
    let vig = pow(smoothstep(0.30, 0.88, d), 1.35) * 0.52;
    ambient *= mix(vec3f(1.0), vec3f(0.42, 0.44, 0.50), vig);
    over = blendOver(over, vec3f(0.01, 0.015, 0.025), vig * 0.42);
  } else if (light == 7u && !hasBaseTex) { // film_grain overlay fallback
    let frame = floor(t * 24.0);
    let g = hash21(floor(screenUv * res * 0.5) + vec2f(frame * 13.7, frame * 7.3)) - 0.5;
    let grainRgb = select(vec3f(0.0), vec3f(1.0), g > 0.0);
    over = blendOver(over, grainRgb, abs(g) * 0.14);
  } else if (light == 8u) { // dream_bloom: Pro-Mist film halation stronger in distant depth planes
    let pulse = 0.11 + sin(t * 0.52) * 0.025;
    let c1 = vec2f(0.5 + sin(t * 0.22) * 0.04, 0.44 + cos(t * 0.18) * 0.03);
    let softVeil = invSmooth(0.0, 1.05, length((worldUv - c1) * vec2f(aspect * 0.78, 1.0)));
    let edgeHalation = smoothstep(0.32, 0.95, length(screenUv - vec2f(0.5))) * 0.42;
    var dream = clamp((softVeil * 0.85 + edgeHalation) * pulse, 0.0, 0.30);
    if (useD) {
      let bgMask = smoothstep(dp.subjectZ * 0.88, max(dp.zP90, dp.subjectZ * 0.92 + 0.001), zScene);
      let bgBloom = mix(0.45, 1.42, bgMask);
      dream = clamp(dream * mix(1.0, bgBloom, ds * 0.82), 0.0, 0.38);
      relight += vec3f(0.28, 0.22, 0.26) * (bgMask * pulse * 1.4 * ds);
    }
    scr = addScreen(scr, vec3f(1.0, 0.90, 0.95), dream);
  } else if (light == 9u) { // scanlines (screen-space)
    let line = 0.5 - 0.5 * cos(screenUv.y * res.y * 3.14159);
    let bar = invSmooth(0.0, 0.08, abs(fract(screenUv.y - t * 0.08) - 0.5));
    let crtVig = smoothstep(0.42, 0.92, length((screenUv - 0.5) * vec2f(1.1, 1.05))) * 0.22;
    over = blendOver(over, vec3f(0.03, 0.07, 0.11), clamp(line * 0.16 + crtVig, 0.0, 0.45));
    scr = addScreen(scr, vec3f(0.35, 0.85, 0.95), bar * 0.07);
  } else if (light == 10u) { // spotlight: theatrical cool ambient contrast + tungsten key relight + volumetric dust cone
    let hasCustomAnchor = layerAnchor.z > 0.5;
    let baseX = 0.5 + sin(t * 0.26) * 0.03;
    let autoX = select(baseX, mix(baseX, dp.subjectUv.x + sin(t * 0.26) * 0.02, 0.78), useD);
    let swayX = select(autoX, layerAnchor.x + sin(t * 0.26) * 0.012, hasCustomAnchor);
    let targetY = select(select(0.54, dp.subjectUv.y + 0.05, useD), layerAnchor.y, hasCustomAnchor);
    let coneHalfWidth = mix(0.09, 0.40, clamp(worldUv.y, 0.0, 1.0));
    let dx = abs(worldUv.x - swayX) / max(0.05, coneHalfWidth);
    let beam = invSmooth(0.28, 1.15, dx) * invSmooth(0.0, 1.15, worldUv.y * 0.72);
    let stagePool = invSmooth(0.0, 0.48, length((worldUv - vec2f(swayX, targetY)) * vec2f(aspect * 0.75, 1.15)));
    var lit = clamp(max(beam * 0.82, stagePool), 0.0, 1.0);
    var volDust = 0.0;
    var rimCatch = 0.0;
    if (useD) {
      let targetZ = select(dp.subjectZ, select(dp.subjectZ, layerAnchor.w, layerAnchor.w > 0.05), hasCustomAnchor);
      let zPool = exp(-abs(zScene - targetZ) / max(1.5, targetZ * 1.08));
      let n = reconstructPosNormal(depthTex, dTuv, texSize, dp);
      let topCatch = 0.65 + 0.35 * clamp(-n.y * 0.70 - n.z * 0.50, 0.0, 1.0);
      let spotTexUv = containUv(vec2f(swayX, 0.04), res, texSize).xy;
      let spotShadow = mix(1.0, sampleSoftShadow(depthTex, dTuv, zScene, spotTexUv, max(0.35, targetZ * 0.88), dp, ign), 0.55 * ds);
      rimCatch = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.2) * clamp(-n.y + 0.35, 0.0, 1.0) * zPool * lit * spotShadow;
      lit *= mix(1.0, (0.38 + 0.62 * zPool) * topCatch * spotShadow, ds * 0.85);
      // Volumetric overhead cone scatter + floating dust motes strictly inside the beam.
      let coneVis = particleVis(zScene, targetZ * 0.92, dp);
      let hazeNoise = 0.72 + 0.28 * fbm(wAuv * 3.0 + vec2f(0.0, -t * 0.07));
      let dustMotes = particleDots(uvMid, aspect, t * 0.75, 13.5, -0.05, 0.45, 0.07, 2.1).x;
      volDust = beam * coneVis * (hazeNoise * 0.11 + dustMotes * 0.16) * ds;
      relight += vec3f(1.04, 0.94, 0.76) * ((lit * 0.40 + rimCatch * 0.48) * ds);
    }
    let shade = 1.0 - lit;
    // Rich cool-indigo stage shadow preserves deep contrast instead of washing to grey.
    ambient *= mix(vec3f(1.0), vec3f(0.36, 0.40, 0.50), shade * 0.82);
    over = blendOver(over, vec3f(0.015, 0.022, 0.042), shade * 0.24);
    scr = addScreen(scr, vec3f(1.0, 0.94, 0.80), clamp(lit * 0.10 + volDust + rimCatch * 0.14, 0.0, 0.36));
  }

  return LayerOut(vec4f(over.rgb, clamp(over.a, 0.0, 1.0)), scr, relight, ambient);
}

fn applyLayerToBase(base: vec4f, lo: LayerOut, weight: f32) -> vec4f {
  let w = clamp(weight, 0.0, 1.0);
  // 1) Albedo-preserving ambient & directional 3D relighting with smooth tanh filmic highlight shoulder.
  var rgb = base.rgb * mix(vec3f(1.0), lo.ambient, w);
  let litBoost = base.rgb * lo.relight * w;
  let boostPeak = max(litBoost.r, max(litBoost.g, litBoost.b));
  if (boostPeak > 0.001) {
    let rawLit = rgb + litBoost;
    let knee = 0.92;
    let softLit = min(rawLit, vec3f(knee)) + (vec3f(1.0) - vec3f(knee)) * tanh(max(vec3f(0.0), rawLit - vec3f(knee)) / (1.0 - knee));
    rgb = max(rgb, softLit);
  }
  // 2) Occlusion-over atmosphere/shading.
  let overA = clamp(lo.over.a * w, 0.0, 1.0);
  rgb = lo.over.rgb * w + rgb * (1.0 - overA);
  // 3) Emissive atmospheric glow / specular / sunbeams (screen blend).
  let scr = clamp(lo.screen * w, vec3f(0.0), vec3f(1.0));
  rgb = rgb + scr * (vec3f(1.0) - rgb);
  return vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)) * base.a, base.a);
}

fn flattenLayerOverlay(lo: LayerOut) -> vec4f {
  let scrA = max(lo.screen.r, max(lo.screen.g, lo.screen.b));
  let rgb = clamp(lo.over.rgb + lo.screen * (vec3f(1.0) - lo.over.rgb), vec3f(0.0), vec3f(1.0));
  let a = clamp(lo.over.a + scrA * (1.0 - lo.over.a), 0.0, 1.0);
  return vec4f(rgb, a);
}

// Entry 1: Single-pass standard shots and cross-dissolves.
@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;
  let res = u.timeParams.xy;
  let t = max(0.0, u.timeParams.z);
  let backT = max(0.0, u.timeParams.w);
  let fadeMix = clamp(u.mixParams.x, 0.0, 1.0);
  let shotSeed = u.mixParams.y;
  let backShotSeed = u.mixParams.z;
  let texMode = u.mixParams.w;
  let camAngle = u.camExtra.x;
  let camBlur = u.camExtra.y;
  let backCamAngle = u.camExtra.z;
  let backCamBlur = u.camExtra.w;
  let cueT = max(0.0, u.cueParams.x);
  let backCueT = max(0.0, u.cueParams.y);
  let rackActive = u.cueParams.z;
  let backRackActive = u.cueParams.w;
  let lightCueT = u.lightningParams.x;
  let backLightCueT = u.lightningParams.y;
  let atmo = u.effectIds.x;
  let light = u.effectIds.y;
  let backAtmo = u.effectIds.z;
  let backLight = u.effectIds.w;

  let frontDp = frontDepthParams();
  let hasBaseTex = texMode >= 0.5;

  if (texMode >= 1.5) {
    let backDp = backDepthParams();
    let backLayer = renderLayer(
      uv, res, backT, backCueT, backLightCueT, backAtmo, backLight, u.backCam, backCamAngle,
      backShotSeed, true, backDepthTex, u.texSizes.xy, backDp, vec4f(0.0), 0.0, false
    );
    let frontLayer = renderLayer(
      uv, res, t, cueT, lightCueT, atmo, light, u.cam, camAngle,
      shotSeed, true, frontDepthTex, u.texSizes.zw, frontDp, u.layerAnchor, 0.0, false
    );
    let backBase = sampleScene(
      backTex, backDepthTex, u.texSizes.xy, uv, res, u.backCam, backCamAngle, backCamBlur, backRackActive,
      backT, backCueT, backLightCueT, backAtmo, backLight, backShotSeed, backDp, true
    );
    let frontBase = sampleScene(
      frontTex, frontDepthTex, u.texSizes.zw, uv, res, u.cam, camAngle, camBlur, rackActive,
      t, cueT, lightCueT, atmo, light, shotSeed, frontDp, true
    );
    let compBackRgb = applyCursorLight(applyLayerToBase(backBase, backLayer, 1.0).rgb, uv, res, u.texSizes.xy, backDepthTex, backDp, u.backCam, backCamAngle);
    let compFrontRgb = applyCursorLight(applyLayerToBase(frontBase, frontLayer, 1.0).rgb, uv, res, u.texSizes.zw, frontDepthTex, frontDp, u.cam, camAngle);
    return mix(vec4f(compBackRgb, 1.0), vec4f(compFrontRgb, 1.0), fadeMix);
  }

  let frontLayer = renderLayer(
    uv, res, t, cueT, lightCueT, atmo, light, u.cam, camAngle,
    shotSeed, hasBaseTex, backDepthTex, u.texSizes.xy, frontDp, u.layerAnchor, 0.0, false
  );
  if (hasBaseTex) {
    let base = sampleScene(
      backTex, backDepthTex, u.texSizes.xy, uv, res, u.cam, camAngle, camBlur, rackActive,
      t, cueT, lightCueT, atmo, light, shotSeed, frontDp, true
    );
    let litRgb = applyCursorLight(applyLayerToBase(base, frontLayer, 1.0).rgb, uv, res, u.texSizes.xy, backDepthTex, frontDp, u.cam, camAngle);
    return vec4f(litRgb, 1.0);
  }
  let frontOverlay = flattenLayerOverlay(frontLayer);
  if (fadeMix < 1.0) {
    let backDp = backDepthParams();
    let backLayer = renderLayer(
      uv, res, backT, backCueT, backLightCueT, backAtmo, backLight, u.backCam, backCamAngle,
      backShotSeed, false, backDepthTex, u.texSizes.xy, backDp, vec4f(0.0), 0.0, false
    );
    return mix(flattenLayerOverlay(backLayer), frontOverlay, fadeMix);
  }

  return frontOverlay;
}

// Entry 2 (Unified SAM Layer Pass 1): Base still with 2.5D parallax, camera shake CA, and optical rack-focus.
@fragment
fn fsBase(in: VSOut) -> @location(0) vec4f {
  let dp = frontDepthParams();
  let res = u.timeParams.xy;
  let t = max(0.0, u.timeParams.z);
  let base = sampleScene(
    backTex, backDepthTex, u.texSizes.xy, in.uv, res, u.cam, u.camExtra.x, u.camExtra.y, u.cueParams.z,
    t, max(0.0, u.cueParams.x), u.lightningParams.x, 0u, 0u, u.mixParams.y, dp, false
  );
  return vec4f(base.rgb, base.a);
}

// Entry 3 (Unified SAM Layer Pass 2): Ping-pong masked & depth-occluded layer with live RT refraction, bloom, SAM light-wrap, and screen/over compositing.
@fragment
fn fsLayer(in: VSOut) -> @location(0) vec4f {
  let res = u.timeParams.xy;
  let aspect = res.x / max(1.0, res.y);
  let dp = frontDepthParams();
  let t = max(0.0, u.timeParams.z);
  let cueT = max(0.0, u.cueParams.x);
  let lightCueT = u.lightningParams.x;
  let shotSeed = u.mixParams.y;
  let atmo = u.effectIds.x;
  let light = u.effectIds.y;

  let dst = textureSampleLevel(backTex, texSampler, in.uv, 0.0);
  let camUv = cameraUv(in.uv, u.cam, u.camExtra.x, aspect, dp);
  let mapped = parallaxContainUv(camUv, res, u.texSizes.xy, backDepthTex, dp, u.cam);
  let tuv = mapped.xy;
  let inside = max(mapped.z, dst.a);

  let intensity = clamp(u.layerParams.x, 0.0, 1.0);
  let maskMode = u.layerParams.y;
  let maskRefZ = u.layerParams.z;
  let hasMask = u.layerParams.w > 0.5;
  let hasDepth = dp.hasDepth > 0.5 && dp.depthStrength > 0.01 && inside > 0.5;
  let zScene = select(dp.subjectZ, decodeDepthFast(backDepthTex, tuv, dp).x, hasDepth);

  var maskW = 1.0;
  if (maskMode > 0.5) {
    let rawMask = select(0.0, textureSampleLevel(maskTex, texSampler, tuv, 0.0).a * inside, hasMask);
    // Volumetric / emissive effects behind or outside a foreground SAM mask softly wrap around its silhouette edge.
    let supportsWrap = atmo == 3u || atmo == 6u || atmo == 7u || light == 1u || light == 3u || light == 5u || light == 8u;
    let rimWrap = select(0.0, smoothstep(0.04, 0.48, rawMask) * smoothstep(0.96, 0.42, rawMask) * 0.24, hasMask && supportsWrap);
    if (maskMode < 1.5) { // inside
      maskW = rawMask;
    } else if (maskMode < 2.5) { // outside
      maskW = clamp(select(1.0, 1.0 - rawMask, hasMask) + rimWrap, 0.0, 1.0);
    } else { // behind: outside silhouette + depth-occluded behind object's metric depth + subtle rim light-wrap
      var baseOut = select(1.0, 1.0 - rawMask, hasMask);
      if (hasDepth && maskRefZ > 0.05) {
        let occ = smoothstep(maskRefZ * 0.78, maskRefZ * 1.08, zScene);
        baseOut *= mix(1.0, occ, dp.depthStrength * 0.90);
      }
      maskW = clamp(baseOut + rimWrap, 0.0, 1.0);
    }
  }

  let weight = maskW * intensity;
  if (weight <= 0.001) {
    return dst;
  }

  var rgb = dst.rgb;
  if (inside > 0.0) {
    let dist = computeDistortion(camUv, aspect, t, cueT, lightCueT, atmo, light, 0.0, shotSeed);
    let wOff = dist.xy * weight;
    let wCa = dist.z * weight;
    let sampleUv = clamp(in.uv + wOff, vec2f(0.001), vec2f(0.999));
    if (abs(wOff.x) + abs(wOff.y) > 0.00005 || wCa > 0.0001) {
      rgb = textureSampleLevel(backTex, texSampler, sampleUv, 0.0).rgb;
      if (wCa > 0.0001) {
        let radial = (in.uv - vec2f(0.5)) * wCa;
        rgb.r = textureSampleLevel(backTex, texSampler, clamp(sampleUv + radial, vec2f(0.001), vec2f(0.999)), 0.0).r;
        rgb.b = textureSampleLevel(backTex, texSampler, clamp(sampleUv - radial, vec2f(0.001), vec2f(0.999)), 0.0).b;
      }
    }

    if (effectNeedsBloom(atmo, light, dist.z, cueT)) {
      let texel = vec2f(1.0) / max(vec2f(64.0), res * 0.45);
      let rBlur = texel * 6.5;
      var taps = array<vec2f, 6>(
        vec2f( 0.340,  0.427), vec2f(-0.618, -0.105), vec2f( 0.564, -0.391),
        vec2f(-0.181,  0.719), vec2f(-0.426, -0.663), vec2f( 0.831,  0.145)
      );
      var blur = vec3f(0.0);
      for (var i: i32 = 0; i < 6; i++) {
        blur += textureSampleLevel(backTex, texSampler, clamp(sampleUv + taps[i] * rBlur, vec2f(0.001), vec2f(0.999)), 0.0).rgb;
      }
      blur *= (1.0 / 6.0);
      rgb = applyHighlightBloom(rgb, blur, t, cueT, lightCueT, atmo, light, shotSeed, weight);
    }

    rgb = applyColorGrade(rgb, in.uv, res, t, atmo, light, weight, zScene, dp, hasDepth);
  }

  let lo = renderLayer(
    in.uv, res, t, cueT, lightCueT, atmo, light, u.cam, u.camExtra.x, shotSeed,
    true, backDepthTex, u.texSizes.xy, dp, u.layerAnchor, maskMode, hasMask
  );
  let composited = applyLayerToBase(vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)), max(inside, dst.a)), lo, weight);
  return vec4f(composited.rgb, max(composited.a, dst.a));
}

// Entry 4 (Unified SAM Layer Pass 3): Present single RT or cross-dissolve backRT -> frontRT + interactive 3D cursor light.
@fragment
fn fsComposite(in: VSOut) -> @location(0) vec4f {
  let res = u.timeParams.xy;
  let backSample = textureSampleLevel(backTex, texSampler, in.uv, 0.0);
  if (u.mixParams.w >= 1.5) {
    let frontSample = textureSampleLevel(frontTex, texSampler, in.uv, 0.0);
    let backLit = applyCursorLight(backSample.rgb, in.uv, res, u.texSizes.xy, backDepthTex, backDepthParams(), u.backCam, u.camExtra.z);
    let frontLit = applyCursorLight(frontSample.rgb, in.uv, res, u.texSizes.zw, frontDepthTex, frontDepthParams(), u.cam, u.camExtra.x);
    return vec4f(mix(backLit, frontLit, clamp(u.mixParams.x, 0.0, 1.0)), 1.0);
  }
  let lit = applyCursorLight(backSample.rgb, in.uv, res, u.texSizes.xy, backDepthTex, frontDepthParams(), u.cam, u.camExtra.x);
  return vec4f(lit, 1.0);
}
`;

const UNIFORM_STRUCT_BYTES = 368;
const UNIFORM_STRIDE = 512;
const UNIFORM_SLOT_FLOATS = UNIFORM_STRIDE / 4;
const MAX_UNIFORM_SLOTS = 48;

let gpuState = "idle"; // "idle" | "probing" | "ready" | "unavailable"
let gpuDevice = null;
let gpuBindGroupLayout = null;
let gpuPipelineLayout = null;
let gpuShaderModule = null;
let gpuPipeline = null;
let gpuBasePipeline = null;
let gpuLayerPipeline = null;
let gpuCompositePipeline = null;
let gpuUniformBuffer = null;
let gpuSampler = null;
let gpuFormat = "bgra8unorm";
let gpuDummyView = null;
let gpuDummyDepthView = null;
let gpuDummyMaskView = null;
let gpuDummyTextures = [];
let maskScratchA = null;
let maskScratchB = null;
let probePromise = null;
let layerPipelinesPromise = null;
const probeListeners = new Set();

const uniformData = new ArrayBuffer(MAX_UNIFORM_SLOTS * UNIFORM_STRIDE);
const uniformFloats = new Float32Array(uniformData);
const uniformUints = new Uint32Array(uniformData);
const uniformBytes = new Uint8Array(uniformData);

const textureSlots = {
  back: null,
  front: null,
  backDepth: null,
  frontDepth: null,
};

const renderTargets = {
  backA: null,
  backB: null,
  frontA: null,
  frontB: null,
};

const maskTextureCache = new Map();
let cachedSingleBindGroup = null;
let cachedSingleViews = [null, null, null, null];

function resetGpuResources() {
  for (const key of Object.keys(textureSlots)) {
    textureSlots[key]?.texture?.destroy();
    textureSlots[key] = null;
  }
  for (const key of Object.keys(renderTargets)) {
    renderTargets[key]?.texture?.destroy();
    renderTargets[key] = null;
  }
  for (const entry of maskTextureCache.values()) {
    entry.texture?.destroy();
  }
  maskTextureCache.clear();
  cachedSingleBindGroup = null;
  cachedSingleViews = [null, null, null, null];
  for (const tex of gpuDummyTextures) {
    try { tex?.destroy(); } catch { /* ignore */ }
  }
  gpuDummyTextures = [];
  gpuDummyView = null;
  gpuDummyDepthView = null;
  gpuDummyMaskView = null;
}

export function gpuStatus() {
  return gpuState;
}

function createSolidTexture(device, rgba) {
  const texture = device.createTexture({
    size: [1, 1],
    format: "rgba8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.writeTexture(
    { texture },
    new Uint8Array(rgba),
    { bytesPerRow: 4, rowsPerImage: 1 },
    { width: 1, height: 1, depthOrArrayLayers: 1 }
  );
  gpuDummyTextures.push(texture);
  return texture.createView();
}

function notifyProbeListeners() {
  for (const fn of probeListeners) {
    try { fn?.(); } catch { /* ignore */ }
  }
}

async function ensureLayerPipelines() {
  if (gpuBasePipeline && gpuLayerPipeline && gpuCompositePipeline) return true;
  if (!gpuDevice || !gpuShaderModule || !gpuPipelineLayout || gpuState !== "ready") return false;
  if (!layerPipelinesPromise) {
    const device = gpuDevice;
    const module = gpuShaderModule;
    const layout = gpuPipelineLayout;
    layerPipelinesPromise = Promise.all([
      device.createRenderPipelineAsync({
        layout,
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fsBase", targets: [{ format: "rgba8unorm" }] },
        primitive: { topology: "triangle-list" },
      }),
      device.createRenderPipelineAsync({
        layout,
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fsLayer", targets: [{ format: "rgba8unorm" }] },
        primitive: { topology: "triangle-list" },
      }),
      device.createRenderPipelineAsync({
        layout,
        vertex: { module, entryPoint: "vs" },
        fragment: { module, entryPoint: "fsComposite", targets: [{ format: gpuFormat }] },
        primitive: { topology: "triangle-list" },
      }),
    ]).then(([basePipeline, layerPipeline, compositePipeline]) => {
      if (gpuDevice !== device || gpuState !== "ready") return false;
      gpuBasePipeline = basePipeline;
      gpuLayerPipeline = layerPipeline;
      gpuCompositePipeline = compositePipeline;
      notifyProbeListeners();
      return true;
    }).catch(() => {
      layerPipelinesPromise = null;
      return false;
    });
  }
  return layerPipelinesPromise;
}

export async function probeWebGPU(onChange, { layers = false } = {}) {
  if (gpuState === "unavailable") return false;
  if (gpuState === "ready") {
    if (layers && !(gpuBasePipeline && gpuLayerPipeline && gpuCompositePipeline) && onChange) {
      probeListeners.add(onChange);
    }
    return layers ? ensureLayerPipelines() : true;
  }
  if (onChange) {
    if (probeListeners.size > 32) probeListeners.clear();
    probeListeners.add(onChange);
  }
  if (!probePromise) {
    const gpu = globalThis.navigator?.gpu;
    if (!gpu?.requestAdapter) {
      gpuState = "unavailable";
      return false;
    }
    gpuState = "probing";
    probePromise = (async () => {
      try {
        const adapter = await gpu.requestAdapter();
        if (!adapter) { gpuState = "unavailable"; return false; }
        const device = await adapter.requestDevice();
        gpuFormat = gpu.getPreferredCanvasFormat?.() || "bgra8unorm";
        const module = device.createShaderModule({ code: WGSL });

        const bindGroupLayout = device.createBindGroupLayout({
          entries: [
            {
              binding: 0,
              visibility: GPUShaderStage.FRAGMENT,
              buffer: { type: "uniform", hasDynamicOffset: true, minBindingSize: UNIFORM_STRUCT_BYTES },
            },
            { binding: 1, visibility: GPUShaderStage.FRAGMENT, sampler: { type: "filtering" } },
            { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 3, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 4, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 5, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
            { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: "float" } },
          ],
        });
        const layout = device.createPipelineLayout({ bindGroupLayouts: [bindGroupLayout] });

        const pipeline = await device.createRenderPipelineAsync({
          layout,
          vertex: { module, entryPoint: "vs" },
          fragment: { module, entryPoint: "fs", targets: [{ format: gpuFormat }] },
          primitive: { topology: "triangle-list" },
        });

        const uniformBuffer = device.createBuffer({
          size: MAX_UNIFORM_SLOTS * UNIFORM_STRIDE,
          usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
        });
        const sampler = device.createSampler({
          magFilter: "linear",
          minFilter: "linear",
          addressModeU: "clamp-to-edge",
          addressModeV: "clamp-to-edge",
        });

        const dummyView = createSolidTexture(device, [0, 0, 0, 0]);
        const dummyDepthView = createSolidTexture(device, [0, 0, 0, 255]);
        const dummyMaskView = createSolidTexture(device, [255, 255, 255, 255]);

        device.lost.then(() => {
          resetGpuResources();
          try { gpuUniformBuffer?.destroy?.(); } catch { /* ignore */ }
          gpuDevice = null;
          gpuBindGroupLayout = null;
          gpuPipelineLayout = null;
          gpuShaderModule = null;
          gpuPipeline = null;
          gpuBasePipeline = null;
          gpuLayerPipeline = null;
          gpuCompositePipeline = null;
          layerPipelinesPromise = null;
          gpuUniformBuffer = null;
          gpuSampler = null;
          configuredCanvases = new WeakSet();
          gpuState = "unavailable";
          notifyProbeListeners();
        });

        gpuDevice = device;
        gpuBindGroupLayout = bindGroupLayout;
        gpuPipelineLayout = layout;
        gpuShaderModule = module;
        gpuPipeline = pipeline;
        gpuUniformBuffer = uniformBuffer;
        gpuSampler = sampler;
        gpuDummyView = dummyView;
        gpuDummyDepthView = dummyDepthView;
        gpuDummyMaskView = dummyMaskView;
        gpuState = "ready";
        notifyProbeListeners();
        return true;
      } catch {
        gpuState = "unavailable";
        return false;
      }
    })();
  }
  const ok = await probePromise;
  return ok && layers ? ensureLayerPipelines() : ok;
}

function readyStill(img) {
  return img?.complete && img.naturalWidth > 0 && img.naturalHeight > 0 && (img.currentSrc || img.src);
}

function syncImageSlot(name, otherName, img, src) {
  if (textureSlots[name]?.src !== src && textureSlots[otherName]?.src === src) {
    [textureSlots[name], textureSlots[otherName]] = [textureSlots[otherName], textureSlots[name]];
  }
  let slot = textureSlots[name];
  if (slot?.src === src) return slot;
  const width = img.naturalWidth, height = img.naturalHeight;
  if (Math.max(width, height) > gpuDevice.limits.maxTextureDimension2D) return null;
  if (!slot || slot.width !== width || slot.height !== height) {
    const texture = gpuDevice.createTexture({
      size: [width, height],
      format: "rgba8unorm",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
    });
    slot?.texture.destroy();
    slot = textureSlots[name] = { texture, view: texture.createView(), width, height, src: null };
  }
  slot.src = null;
  gpuDevice.queue.copyExternalImageToTexture({ source: img }, { texture: slot.texture }, [width, height]);
  slot.src = src;
  return slot;
}

function syncStillTexture(name, img, src) {
  return syncImageSlot(name, name === "back" ? "front" : "back", img, src);
}

function syncDepthTexture(name, img, src) {
  return syncImageSlot(name, name === "backDepth" ? "frontDepth" : "backDepth", img, src);
}

function syncRenderTarget(name, width, height) {
  let rt = renderTargets[name];
  if (rt && rt.width === width && rt.height === height) return rt;
  rt?.texture.destroy();
  const texture = gpuDevice.createTexture({
    size: [width, height],
    format: "rgba8unorm",
    usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
  });
  rt = renderTargets[name] = { texture, view: texture.createView(), width, height };
  return rt;
}

function syncMaskTexture(hostDoc, maskImages, feather, maskUrls) {
  const readyMasks = (maskImages || []).filter((img) => readyStill(img));
  if (!readyMasks.length || (maskUrls?.length && readyMasks.length !== maskUrls.length)) return null;
  const first = readyMasks[0];
  const maskScale = Math.min(1, 1280 / Math.max(first.naturalWidth, first.naturalHeight));
  const mw = Math.max(1, Math.round(first.naturalWidth * maskScale));
  const mh = Math.max(1, Math.round(first.naturalHeight * maskScale));
  const fVal = feather ?? 1;
  const urlKey = maskUrls?.length ? maskUrls.join("|") : readyMasks.map((m) => m.currentSrc || m.src).join("|");
  const key = `${urlKey}@${fVal}@${mw}x${mh}`;
  const cached = maskTextureCache.get(key);
  if (cached) {
    maskTextureCache.delete(key);
    maskTextureCache.set(key, cached);
    return cached;
  }

  if (!maskScratchA) {
    maskScratchA = hostDoc.createElement("canvas").getContext("2d");
    maskScratchB = hostDoc.createElement("canvas").getContext("2d");
  }
  if (!maskScratchA || !maskScratchB) return null;
  maskScratchA.canvas.width = mw;
  maskScratchA.canvas.height = mh;
  maskScratchA.clearRect(0, 0, mw, mh);
  for (const img of readyMasks) {
    maskScratchA.drawImage(img, 0, 0, mw, mh);
  }
  let uploadSource = maskScratchA.canvas;
  if (fVal > 0) {
    maskScratchB.canvas.width = mw;
    maskScratchB.canvas.height = mh;
    maskScratchB.clearRect(0, 0, mw, mh);
    maskScratchB.save();
    maskScratchB.filter = `blur(${fVal * Math.max(mw, mh) / 1280}px)`;
    maskScratchB.drawImage(maskScratchA.canvas, 0, 0, mw, mh);
    maskScratchB.restore();
    uploadSource = maskScratchB.canvas;
  }

  const texture = gpuDevice.createTexture({
    size: [mw, mh],
    format: "rgba8unorm",
    usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST | GPUTextureUsage.RENDER_ATTACHMENT,
  });
  gpuDevice.queue.copyExternalImageToTexture({ source: uploadSource }, { texture }, [mw, mh]);
  const entry = { texture, view: texture.createView(), width: mw, height: mh };
  maskTextureCache.set(key, entry);
  while (maskTextureCache.size > 32) {
    const oldest = maskTextureCache.keys().next().value;
    maskTextureCache.get(oldest)?.texture?.destroy();
    maskTextureCache.delete(oldest);
  }
  return entry;
}

function createLayerBindGroup(backView, frontView, backDepthView, frontDepthView, maskView) {
  return gpuDevice.createBindGroup({
    layout: gpuBindGroupLayout,
    entries: [
      { binding: 0, resource: { buffer: gpuUniformBuffer, offset: 0, size: UNIFORM_STRUCT_BYTES } },
      { binding: 1, resource: gpuSampler },
      { binding: 2, resource: backView || gpuDummyView },
      { binding: 3, resource: frontView || gpuDummyView },
      { binding: 4, resource: backDepthView || gpuDummyDepthView },
      { binding: 5, resource: frontDepthView || gpuDummyDepthView },
      { binding: 6, resource: maskView || gpuDummyMaskView },
    ],
  });
}

function getGpuCanvas(hostCanvas, create) {
  const parent = hostCanvas.parentElement;
  if (!parent) return null;
  let gpuCanvas = parent.querySelector(".still-effects-gpu");
  if (!gpuCanvas && create) {
    gpuCanvas = hostCanvas.ownerDocument.createElement("canvas");
    gpuCanvas.className = "still-effects still-effects-gpu";
    gpuCanvas.setAttribute("aria-hidden", "true");
    hostCanvas.after(gpuCanvas);
  }
  return gpuCanvas;
}

export function clearWebGPU(hostCanvas) {
  const gpuCanvas = getGpuCanvas(hostCanvas, false);
  if (gpuCanvas) gpuCanvas.style.visibility = "hidden";
  if (hostCanvas.style) hostCanvas.style.visibility = "visible";
}

export function destroyWebGPUCanvas(hostCanvas) {
  const gpuCanvas = getGpuCanvas(hostCanvas, false);
  if (gpuCanvas) {
    configuredCanvases.delete(gpuCanvas);
    try { gpuCanvas.getContext("webgpu")?.unconfigure?.(); } catch { /* ignore */ }
    gpuCanvas.remove();
  }
  if (hostCanvas?.style) hostCanvas.style.visibility = "visible";
}

let configuredCanvases = new WeakSet();
function prepareContext(hostCanvas, w, h) {
  const gpuCanvas = getGpuCanvas(hostCanvas, true);
  if (!gpuCanvas) return null;
  const ctx = gpuCanvas.getContext("webgpu");
  if (!ctx) return null;
  const resized = gpuCanvas.width !== w || gpuCanvas.height !== h;
  if (resized) {
    gpuCanvas.width = w;
    gpuCanvas.height = h;
  }
  if (!configuredCanvases.has(gpuCanvas) || resized) {
    ctx.configure({
      device: gpuDevice,
      format: gpuFormat,
      alphaMode: "premultiplied",
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });
    configuredCanvases.add(gpuCanvas);
  }
  return { gpuCanvas, ctx };
}

function writeDepthUniforms(baseFloatIdx, meta, hasDepth) {
  const valid = Boolean(hasDepth && meta && (meta.inv_max ?? 0) > (meta.inv_min ?? 0));
  uniformFloats[baseFloatIdx + 0] = valid ? 1 : 0;
  uniformFloats[baseFloatIdx + 1] = valid ? (meta.depth_strength ?? 1) : 0;
  uniformFloats[baseFloatIdx + 2] = meta?.inv_min ?? 0;
  uniformFloats[baseFloatIdx + 3] = meta?.inv_max ?? 1;

  const subjectZ = meta?.subject_z ?? 4;
  const fPxNorm = (meta?.f_px && meta?.width && meta?.height)
    ? meta.f_px / Math.max(meta.width, meta.height)
    : 1.1;
  uniformFloats[baseFloatIdx + 4] = subjectZ;
  uniformFloats[baseFloatIdx + 5] = meta?.rack_start_z ?? 12;
  uniformFloats[baseFloatIdx + 6] = fPxNorm;
  uniformFloats[baseFloatIdx + 7] = meta?.parallax_scale ?? 1;

  uniformFloats[baseFloatIdx + 8] = meta?.z_p10 ?? 2;
  uniformFloats[baseFloatIdx + 9] = meta?.z_p25 ?? 4;
  uniformFloats[baseFloatIdx + 10] = meta?.z_p50 ?? 8;
  uniformFloats[baseFloatIdx + 11] = meta?.z_p90 ?? 24;

  uniformFloats[baseFloatIdx + 12] = meta?.warm_anchor?.u ?? 0.5;
  uniformFloats[baseFloatIdx + 13] = meta?.warm_anchor?.v ?? 0.62;
  uniformFloats[baseFloatIdx + 14] = meta?.warm_anchor?.z ?? subjectZ;
  uniformFloats[baseFloatIdx + 15] = meta?.warm_anchor?.strength ?? 0.45;

  uniformFloats[baseFloatIdx + 16] = meta?.sky_dir?.u ?? 0.26;
  uniformFloats[baseFloatIdx + 17] = meta?.sky_dir?.v ?? 0.12;
  uniformFloats[baseFloatIdx + 18] = meta?.subject_uv?.[0] ?? 0.5;
  uniformFloats[baseFloatIdx + 19] = meta?.subject_uv?.[1] ?? 0.46;
}

const DEG_TO_RAD = Math.PI / 180;
const IDENTITY_CAM = { tx: 0, ty: 0, scale: 1, shake: 0, angle: 0, blur: 0 };

function writeShotUniformSlot(slotIdx, {
  w, h, seconds, backSeconds = 0, fadeMix = 1, shotSeed = 0, backShotSeed = 0, texMode = 0,
  cam = IDENTITY_CAM, backCam = IDENTITY_CAM, backW = w, backH = h, frontW = w, frontH = h,
  cueTime = seconds, backCueTime = backSeconds, rackActive = 0, backRackActive = 0,
  lightningCueTime = -1, backLightningCueTime = -1,
  atmoId = 0, lightId = 0, backAtmoId = 0, backLightId = 0,
  depthMeta = null, hasDepth = false, backDepthMeta = null, hasBackDepth = false,
  intensity = 1, maskMode = 0, maskRefZ = 0, hasMask = false,
  layerAnchor = null, pointer = null,
}) {
  const b = slotIdx * UNIFORM_SLOT_FLOATS;
  uniformFloats[b + 0] = w;
  uniformFloats[b + 1] = h;
  uniformFloats[b + 2] = seconds;
  uniformFloats[b + 3] = backSeconds;

  uniformFloats[b + 4] = fadeMix;
  uniformFloats[b + 5] = shotSeed;
  uniformFloats[b + 6] = backShotSeed;
  uniformFloats[b + 7] = texMode;

  uniformFloats[b + 8] = (cam.tx || 0) / 100;
  uniformFloats[b + 9] = (cam.ty || 0) / 100;
  uniformFloats[b + 10] = cam.scale || 1;
  uniformFloats[b + 11] = cam.shake || 0;

  uniformFloats[b + 12] = (backCam.tx || 0) / 100;
  uniformFloats[b + 13] = (backCam.ty || 0) / 100;
  uniformFloats[b + 14] = backCam.scale || 1;
  uniformFloats[b + 15] = backCam.shake || 0;

  uniformFloats[b + 16] = backW;
  uniformFloats[b + 17] = backH;
  uniformFloats[b + 18] = frontW;
  uniformFloats[b + 19] = frontH;

  uniformFloats[b + 20] = (cam.angle || 0) * DEG_TO_RAD;
  uniformFloats[b + 21] = cam.blur || 0;
  uniformFloats[b + 22] = (backCam.angle || 0) * DEG_TO_RAD;
  uniformFloats[b + 23] = backCam.blur || 0;

  uniformFloats[b + 24] = cueTime;
  uniformFloats[b + 25] = backCueTime;
  uniformFloats[b + 26] = rackActive ? 1 : 0;
  uniformFloats[b + 27] = backRackActive ? 1 : 0;

  uniformUints[b + 28] = atmoId;
  uniformUints[b + 29] = lightId;
  uniformUints[b + 30] = backAtmoId;
  uniformUints[b + 31] = backLightId;

  writeDepthUniforms(b + 32, depthMeta, hasDepth);
  writeDepthUniforms(b + 52, backDepthMeta, hasBackDepth);

  uniformFloats[b + 72] = intensity;
  uniformFloats[b + 73] = maskMode;
  uniformFloats[b + 74] = maskRefZ;
  uniformFloats[b + 75] = hasMask ? 1 : 0;

  uniformFloats[b + 76] = lightningCueTime;
  uniformFloats[b + 77] = backLightningCueTime;
  uniformFloats[b + 78] = depthMeta?.focus_z ?? 0;
  uniformFloats[b + 79] = backDepthMeta?.focus_z ?? 0;

  const hasAnchor = Boolean(layerAnchor && Number.isFinite(layerAnchor.u) && Number.isFinite(layerAnchor.v));
  uniformFloats[b + 80] = hasAnchor ? layerAnchor.u : 0.5;
  uniformFloats[b + 81] = hasAnchor ? layerAnchor.v : 0.5;
  uniformFloats[b + 82] = hasAnchor ? 1 : 0;
  uniformFloats[b + 83] = hasAnchor && Number.isFinite(layerAnchor.z) ? layerAnchor.z : 0;

  uniformFloats[b + 84] = pointer?.u ?? 0.5;
  uniformFloats[b + 85] = pointer?.v ?? 0.5;
  uniformFloats[b + 86] = pointer?.active ?? 0;
  uniformFloats[b + 87] = pointer?.mode ?? 0;

  uniformFloats[b + 88] = pointer?.parallaxX ?? 0;
  uniformFloats[b + 89] = pointer?.parallaxY ?? 0;
  uniformFloats[b + 90] = pointer?.depthZ ?? 0;
  uniformFloats[b + 91] = 0;
}

const IMAGE_ATMOSPHERE = new Set(["rain", "fog", "sunbeams", "smoke", "underwater"].map((id) => ATMO_IDS[id]));
const IMAGE_LIGHT = new Set(Object.values(LIGHT_IDS).filter((id) => id !== LIGHT_IDS.vignette));
const camMoves = (cam) => Boolean(
  cam && (
    cam.blur || cam.shake ||
    Math.abs(cam.tx || 0) > 0.001 ||
    Math.abs(cam.ty || 0) > 0.001 ||
    Math.abs((cam.scale ?? 1) - 1) > 0.001 ||
    Math.abs(cam.angle || 0) > 0.001
  )
);
const pointerEngaged = (pointer) => Boolean(
  pointer && (
    (pointer.active ?? 0) > 0.01 && (pointer.mode === 1 || Math.abs(pointer.parallaxX || 0) > 0.002 || Math.abs(pointer.parallaxY || 0) > 0.002) ||
    Math.abs(pointer.parallaxX || 0) > 0.002 ||
    Math.abs(pointer.parallaxY || 0) > 0.002
  )
);
const usesImage = (atmo, light, cam, hasDepth, rackActive, pointer) =>
  IMAGE_ATMOSPHERE.has(atmo) ||
  IMAGE_LIGHT.has(light) ||
  cam?.blur ||
  cam?.shake ||
  rackActive ||
  (Boolean(pointer) && (pointer.active ?? 0) > 0.01 && pointer.mode === 1) ||
  (Boolean(hasDepth) && (atmo > 0 || light > 0 || camMoves(cam) || pointerEngaged(pointer)));

export function renderWebGPU(hostCanvas, atmoId, lightId, seconds, w, h, scene = null) {
  if (gpuState !== "ready" || !gpuDevice || !gpuPipeline) return false;
  const fading = Boolean(scene?.fading);
  const backAtmoId = fading ? (scene.backAtmoId || 0) : 0;
  const backLightId = fading ? (scene.backLightId || 0) : 0;
  const backSrc = readyStill(scene?.stillBack);
  const frontSrc = fading && readyStill(scene.stillFront);

  const depthBackImg = fading ? (scene?.backDepthImage ?? null) : scene?.depthImage;
  const depthFrontImg = fading ? scene?.depthImage : null;
  const depthBackSrc = readyStill(depthBackImg);
  const depthFrontSrc = readyStill(depthFrontImg);
  const depthBackMeta = fading ? (scene?.backDepthMeta ?? null) : scene?.depthMeta;
  const depthFrontMeta = fading ? scene?.depthMeta : null;
  const hasBackDepth = Boolean(depthBackSrc && depthBackMeta && (depthBackMeta.depth_strength ?? 1) > 0.01);
  const hasFrontDepth = Boolean(depthFrontSrc && depthFrontMeta && (depthFrontMeta.depth_strength ?? 1) > 0.01);
  const rackActive = Boolean(scene?.rackActive);
  const backRackActive = Boolean(scene?.backRackActive);

  const pointer = scene?.pointer || null;
  let back = null, front = null, backDepth = null, frontDepth = null;
  if (
    backSrc && (!fading || frontSrc) && (
      usesImage(atmoId, lightId, scene?.cam, fading ? hasFrontDepth : hasBackDepth, rackActive || scene?.depthMeta?.focus_z, pointer) ||
      (fading && usesImage(backAtmoId, backLightId, scene?.backCam, hasBackDepth, backRackActive || scene?.backDepthMeta?.focus_z, pointer))
    )
  ) {
    try {
      back = syncStillTexture("back", scene.stillBack, backSrc);
      if (back && hasBackDepth) {
        backDepth = syncDepthTexture("backDepth", depthBackImg, depthBackSrc);
      }
      if (fading && back) {
        front = frontSrc === backSrc ? back : syncStillTexture("front", scene.stillFront, frontSrc);
        if (!front) {
          back = null;
        } else if (hasFrontDepth) {
          frontDepth = depthFrontSrc === depthBackSrc && backDepth
            ? backDepth
            : syncDepthTexture("frontDepth", depthFrontImg, depthFrontSrc);
        }
      }
    } catch {
      back = null;
    }
  }

  const texMode = front ? 2 : back ? 1 : 0;
  if (texMode) {
    const maxDim = Math.min(1920, Math.max(1280, back?.width || 0, back?.height || 0, front?.width || 0, front?.height || 0));
    const ratio = Math.min(globalThis.devicePixelRatio || 1, maxDim / Math.max(w, h));
    w = Math.max(1, Math.round(w * ratio));
    h = Math.max(1, Math.round(h * ratio));
  } else {
    const ratio = Math.min(1, 960 / Math.max(w, h));
    w = Math.max(1, Math.round(w * ratio));
    h = Math.max(1, Math.round(h * ratio));
  }

  const target = prepareContext(hostCanvas, w, h);
  if (!target) return false;
  const { gpuCanvas, ctx } = target;

  const fadeMix = fading ? Math.max(0, Math.min(1, scene?.fadeMix ?? 1)) : 1;
  writeShotUniformSlot(0, {
    w, h,
    seconds,
    backSeconds: scene?.backElapsed ?? 0,
    fadeMix,
    shotSeed: scene?.shotIndex ?? 0,
    backShotSeed: scene?.backShotIndex ?? 0,
    texMode,
    cam: scene?.cam || IDENTITY_CAM,
    backCam: scene?.backCam || IDENTITY_CAM,
    backW: back?.width ?? w,
    backH: back?.height ?? h,
    frontW: front?.width ?? w,
    frontH: front?.height ?? h,
    cueTime: scene?.cueElapsed ?? seconds,
    backCueTime: scene?.backCueElapsed ?? (scene?.backElapsed ?? 0),
    lightningCueTime: scene?.lightningCueElapsed ?? -1,
    backLightningCueTime: scene?.backLightningCueElapsed ?? -1,
    rackActive,
    backRackActive,
    atmoId,
    lightId,
    backAtmoId,
    backLightId,
    depthMeta: fading ? depthFrontMeta : depthBackMeta,
    hasDepth: fading ? Boolean(frontDepth) : Boolean(backDepth),
    backDepthMeta: depthBackMeta,
    hasBackDepth: Boolean(backDepth),
    pointer,
  });
  gpuDevice.queue.writeBuffer(gpuUniformBuffer, 0, uniformBytes, 0, UNIFORM_STRUCT_BYTES);

  const v0 = back?.view || gpuDummyView;
  const v1 = front?.view || gpuDummyView;
  const v2 = backDepth?.view || gpuDummyDepthView;
  const v3 = frontDepth?.view || gpuDummyDepthView;
  if (
    !cachedSingleBindGroup ||
    cachedSingleViews[0] !== v0 ||
    cachedSingleViews[1] !== v1 ||
    cachedSingleViews[2] !== v2 ||
    cachedSingleViews[3] !== v3
  ) {
    cachedSingleBindGroup = createLayerBindGroup(v0, v1, v2, v3, gpuDummyMaskView);
    cachedSingleViews = [v0, v1, v2, v3];
  }
  const bindGroup = cachedSingleBindGroup;
  const encoder = gpuDevice.createCommandEncoder();
  const pass = encoder.beginRenderPass({
    colorAttachments: [{
      view: ctx.getCurrentTexture().createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 0 },
      loadOp: "clear",
      storeOp: "store",
    }],
  });
  pass.setPipeline(gpuPipeline);
  pass.setBindGroup(0, bindGroup, [0]);
  pass.draw(3);
  pass.end();
  gpuDevice.queue.submit([encoder.finish()]);

  gpuCanvas.style.visibility = "visible";
  if (hostCanvas.style) hostCanvas.style.visibility = "hidden";
  return true;
}

const MASK_MODE_IDS = { full_frame: 0, inside: 1, outside: 2, behind: 3 };

export function warmWebGPUAssets(hostDoc, layers) {
  if (!hostDoc || !layers?.length || gpuState === "unavailable") return false;
  if (!gpuLayerPipeline || gpuState !== "ready") {
    probeWebGPU(null, { layers: true });
    return false;
  }
  for (const layer of layers) {
    if (MASK_MODE_IDS[layer.mode] > 0 &&
        !syncMaskTexture(hostDoc, layer.maskImages, layer.feather, layer.maskUrls)) return false;
  }
  return true;
}

export function renderWebGPULayers(hostCanvas, layers, seconds, w, h, scene = null) {
  if (gpuState !== "ready" || !gpuDevice) return false;
  if (!gpuBasePipeline || !gpuLayerPipeline || !gpuCompositePipeline) {
    ensureLayerPipelines();
    return false;
  }
  const fading = Boolean(scene?.fading && (scene?.fadeMix ?? 1) < 1);
  const backSrc = readyStill(scene?.stillBack);
  const frontSrc = fading && readyStill(scene?.stillFront);
  if (!backSrc || (fading && !frontSrc)) return false;

  const backDepthImg = fading ? (scene.backDepthImage ?? null) : scene.depthImage;
  const backDepthMeta = fading ? (scene.backDepthMeta ?? null) : scene.depthMeta;
  const hasBackDepth = Boolean(backDepthMeta && (backDepthMeta.depth_strength ?? 1) > 0.01 && readyStill(backDepthImg));
  const fDepthSrc = fading ? readyStill(scene.depthImage) : null;
  const hasFrontDepth = Boolean(fading && scene.depthMeta && (scene.depthMeta.depth_strength ?? 1) > 0.01 && fDepthSrc);

  let stillBack, stillFront = null, backDepth = null, frontDepth = null;
  try {
    stillBack = syncStillTexture("back", scene.stillBack, backSrc);
    if (!stillBack) return false;
    if (hasBackDepth) {
      backDepth = syncDepthTexture("backDepth", backDepthImg, readyStill(backDepthImg));
    }
    if (fading) {
      stillFront = frontSrc === backSrc ? stillBack : syncStillTexture("front", scene.stillFront, frontSrc);
      if (!stillFront) return false;
      if (hasFrontDepth) {
        frontDepth = fDepthSrc === readyStill(backDepthImg) && backDepth
          ? backDepth
          : syncDepthTexture("frontDepth", scene.depthImage, fDepthSrc);
      }
    }
  } catch {
    return false;
  }

  const maxDim = Math.min(1920, Math.max(1280, stillBack.width, stillBack.height, stillFront?.width || 0, stillFront?.height || 0));
  const ratio = Math.min(globalThis.devicePixelRatio || 1, maxDim / Math.max(w, h));
  w = Math.max(1, Math.round(w * ratio));
  h = Math.max(1, Math.round(h * ratio));
  const target = prepareContext(hostCanvas, w, h);
  if (!target) return false;
  const { gpuCanvas, ctx } = target;

  const pointer = scene?.pointer || null;
  let nextSlot = 0;
  const passOps = [];

  function resolveLayerAnchor(layer, maskMode) {
    if (Array.isArray(layer.anchor) && layer.anchor.length === 2) {
      return { u: Number(layer.anchor[0]), v: Number(layer.anchor[1]), z: 0 };
    }
    if (maskMode === 1 && layer.preset === "sunbeams" && Array.isArray(layer.region_box) && layer.region_box.length === 4) {
      const [x0, y0, x1, y1] = layer.region_box;
      return { u: (x0 + x1) * 0.5, v: Math.max(0.03, y0 * 0.72 + y1 * 0.28), z: layer.region_depth_m ?? 0 };
    }
    if (maskMode > 0 && Array.isArray(layer.region_center) && layer.region_center.length === 2) {
      return { u: Number(layer.region_center[0]), v: Number(layer.region_center[1]), z: layer.region_depth_m ?? 0 };
    }
    return null;
  }

  function scheduleShot(prefix, stillSlot, depthSlot, depthMeta, cam, shotT, shotCueT, shotLightCueT, shotSeed, shotLayers) {
    const rtA = syncRenderTarget(`${prefix}A`, w, h);
    let currentRt = rtA;
    let scratchRt = null;
    const rackActive = Boolean((shotLayers || []).some((l) => l.preset === "rack_focus"));
    const baseSlot = nextSlot++;
    if (baseSlot >= MAX_UNIFORM_SLOTS) return null;
    writeShotUniformSlot(baseSlot, {
      w, h,
      seconds: shotT,
      fadeMix: 1,
      shotSeed,
      texMode: 1,
      cam: cam || IDENTITY_CAM,
      backW: stillSlot.width,
      backH: stillSlot.height,
      cueTime: shotCueT,
      lightningCueTime: shotLightCueT,
      rackActive,
      depthMeta,
      hasDepth: Boolean(depthSlot),
      pointer,
    });
    const baseBind = createLayerBindGroup(stillSlot.view, null, depthSlot?.view, null, null);
    passOps.push({ kind: "base", rtView: currentRt.view, slot: baseSlot, bindGroup: baseBind });

    for (const layer of shotLayers || []) {
      const preset = layer.preset;
      const atmoId = ATMO_IDS[preset] || 0;
      const lightId = LIGHT_IDS[preset] || 0;
      if (!atmoId && !lightId) continue;
      const slot = nextSlot++;
      if (slot >= MAX_UNIFORM_SLOTS) return null;
      if (!scratchRt) scratchRt = syncRenderTarget(`${prefix}B`, w, h);
      const dstRt = currentRt === rtA ? scratchRt : rtA;
      const maskModeName = layer.mode || "full_frame";
      const maskMode = MASK_MODE_IDS[maskModeName] ?? 0;
      let maskEntry = null;
      if (maskMode > 0 && layer.maskImages?.length) {
        maskEntry = syncMaskTexture(hostCanvas.ownerDocument, layer.maskImages, layer.feather, layer.maskUrls);
      }
      if (maskMode > 0 && !maskEntry) continue;
      writeShotUniformSlot(slot, {
        w, h,
        seconds: shotT,
        fadeMix: 1,
        shotSeed,
        texMode: 1,
        cam: cam || IDENTITY_CAM,
        backW: stillSlot.width,
        backH: stillSlot.height,
        cueTime: shotCueT,
        lightningCueTime: shotLightCueT,
        rackActive,
        atmoId,
        lightId,
        depthMeta,
        hasDepth: Boolean(depthSlot),
        intensity: layer.intensity ?? 1,
        maskMode,
        maskRefZ: layer.region_depth_m ?? 0,
        hasMask: Boolean(maskEntry),
        layerAnchor: resolveLayerAnchor(layer, maskMode),
        pointer,
      });
      const layerBind = createLayerBindGroup(currentRt.view, stillSlot.view, depthSlot?.view, null, maskEntry?.view);
      passOps.push({ kind: "layer", rtView: dstRt.view, slot, bindGroup: layerBind });
      currentRt = dstRt;
    }
    return currentRt.view;
  }

  const backLayers = fading ? (scene.backLayers ?? []) : (layers ?? []);
  const backCam = fading ? (scene.backCam || IDENTITY_CAM) : (scene?.cam || IDENTITY_CAM);
  const backT = fading ? Math.max(0, scene.backElapsed ?? 0) : Math.max(0, seconds);
  const backCueT = fading ? Math.max(0, scene.backCueElapsed ?? backT) : Math.max(0, scene?.cueElapsed ?? seconds);
  const backLightCueT = fading ? (scene.backLightningCueElapsed ?? -1) : (scene?.lightningCueElapsed ?? -1);
  const backSeed = fading ? (scene.backShotIndex ?? 0) : (scene?.shotIndex ?? 0);
  const backMeta = fading ? (scene.backDepthMeta ?? null) : scene?.depthMeta;

  const finalBackView = scheduleShot("back", stillBack, backDepth, backMeta, backCam, backT, backCueT, backLightCueT, backSeed, backLayers);
  if (!finalBackView) return false;

  let finalFrontView = null;
  if (fading) {
    finalFrontView = scheduleShot("front", stillFront, frontDepth, scene?.depthMeta, scene?.cam, Math.max(0, seconds),
      Math.max(0, scene?.cueElapsed ?? seconds), scene?.lightningCueElapsed ?? -1, scene?.shotIndex ?? 0, layers ?? []);
    if (!finalFrontView) return false;
  }

  const presentSlot = nextSlot++;
  if (presentSlot >= MAX_UNIFORM_SLOTS) return false;
  writeShotUniformSlot(presentSlot, {
    w, h,
    seconds,
    fadeMix: fading ? Math.max(0, Math.min(1, scene?.fadeMix ?? 1)) : 1,
    texMode: fading ? 2 : 1,
    cam: scene?.cam || IDENTITY_CAM,
    backCam: fading ? (scene?.backCam || IDENTITY_CAM) : (scene?.cam || IDENTITY_CAM),
    backW: stillBack.width,
    backH: stillBack.height,
    frontW: stillFront?.width ?? stillBack.width,
    frontH: stillFront?.height ?? stillBack.height,
    depthMeta: fading ? scene?.depthMeta : backMeta,
    hasDepth: fading ? Boolean(frontDepth) : Boolean(backDepth),
    backDepthMeta: backMeta,
    hasBackDepth: Boolean(backDepth),
    pointer,
  });
  const presentBind = createLayerBindGroup(finalBackView, finalFrontView, backDepth?.view, frontDepth?.view, null);

  gpuDevice.queue.writeBuffer(gpuUniformBuffer, 0, uniformBytes, 0, nextSlot * UNIFORM_STRIDE);

  const encoder = gpuDevice.createCommandEncoder();
  for (const op of passOps) {
    const pass = encoder.beginRenderPass({
      colorAttachments: [{
        view: op.rtView,
        clearValue: { r: 0, g: 0, b: 0, a: 1 },
        loadOp: "clear",
        storeOp: "store",
      }],
    });
    pass.setPipeline(op.kind === "base" ? gpuBasePipeline : gpuLayerPipeline);
    pass.setBindGroup(0, op.bindGroup, [op.slot * UNIFORM_STRIDE]);
    pass.draw(3);
    pass.end();
  }

  const finalPass = encoder.beginRenderPass({
    colorAttachments: [{
      view: ctx.getCurrentTexture().createView(),
      clearValue: { r: 0, g: 0, b: 0, a: 0 },
      loadOp: "clear",
      storeOp: "store",
    }],
  });
  finalPass.setPipeline(gpuCompositePipeline);
  finalPass.setBindGroup(0, presentBind, [presentSlot * UNIFORM_STRIDE]);
  finalPass.draw(3);
  finalPass.end();
  gpuDevice.queue.submit([encoder.finish()]);

  gpuCanvas.style.visibility = "visible";
  if (hostCanvas.style) hostCanvas.style.visibility = "hidden";
  return true;
}
