// Modular WGSL shader sources for Sound Stage's WebGPU effects compositor.
// Split into logical sections so uniforms, depth/parallax/lighting math, procedural
// atmosphere/lighting layers, and fragment entry points stay maintainable.

const WGSL_UNIFORMS_AND_COMMON = /* wgsl */ `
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

// Cached per-pixel parallax mapping & surface depth shared across sampleScene, renderLayer, and applyCursorLight.
struct ParallaxSample {
  tuv: vec2f,
  inside: f32,
  zScene: f32,
  skyScene: f32,
  valid: bool,
};

struct ParallaxHit {
  tuv: vec2f,
  bgUv: vec2f,
  inside: f32,
  disocc: f32,
  dBg: f32,
};

struct SceneResult {
  color: vec4f,
  px: ParallaxSample,
};

@group(0) @binding(0) var<uniform> u: Uniforms;
@group(0) @binding(1) var texSampler: sampler;
@group(0) @binding(2) var backTex: texture_2d<f32>;
@group(0) @binding(3) var frontTex: texture_2d<f32>;
@group(0) @binding(4) var backDepthTex: texture_2d<f32>;
@group(0) @binding(5) var frontDepthTex: texture_2d<f32>;
@group(0) @binding(6) var maskTex: texture_2d<f32>;
@group(0) @binding(7) var backBgTex: texture_2d<f32>;
@group(0) @binding(8) var frontBgTex: texture_2d<f32>;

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

fn emptyParallax(dp: DepthParams) -> ParallaxSample {
  return ParallaxSample(vec2f(0.5), 0.0, dp.subjectZ, 0.0, false);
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

fn fbm3(p_in: vec2f) -> f32 {
  var p = p_in;
  var v = 0.0;
  var a = 0.5;
  let rot = mat2x2f(0.8, 0.6, -0.6, 0.8);
  for (var i: i32 = 0; i < 3; i++) {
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

fn interleavedGradientNoise(pixelPos: vec2f) -> f32 {
  return fract(52.9829189 * fract(dot(pixelPos, vec2f(0.06711056, 0.00583715))));
}
`;

const WGSL_DEPTH_AND_GEOMETRY = /* wgsl */ `
// Exact integer tap decoder for 16-bit packed RG8 inverse depth + B sky mask (never hardware-linear filtered).
fn decodeDepthTap(depthTex: texture_2d<f32>, coord: vec2i, dims: vec2i, dp: DepthParams) -> vec2f {
  let c = clamp(coord, vec2i(0), dims - vec2i(1));
  let px = textureLoad(depthTex, c, 0);
  let q = round(px.r * 255.0) * 256.0 + round(px.g * 255.0);
  let uNorm = clamp(q * (1.0 / 65535.0), 0.0, 1.0);
  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  return vec2f(dp.invMin + uNorm * invSpan, px.b);
}

// Direct normalized inverse depth in [0, 1] (0 = far/sky, 1 = nearest) with zero divisions for ray-marching.
fn decodeNormInvDepthFast(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i) -> f32 {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  let px = textureLoad(depthTex, c, 0);
  let q = round(px.r * 255.0) * 256.0 + round(px.g * 255.0);
  return clamp(q * (1.0 / 65535.0), 0.0, 1.0);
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
  let res = mix(mix(t00, t10, f.x), mix(t01, t11, f.x), f.y);
  let invZ = res.x;
  let z = clamp(1.0 / max(invZ, 1e-4), 0.1, 150.0);
  let uNorm = clamp((invZ - dp.invMin) / max(1e-4, dp.invMax - dp.invMin), 0.0, 1.0);
  return vec4f(z, invZ, uNorm, res.y);
}

// Fast single-tap depth lookup with precomputed texture dimensions -> (zMeters, skyMask).
fn decodeDepthFastDims(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i, dp: DepthParams) -> vec2f {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  let tap = decodeDepthTap(depthTex, c, dims, dp);
  let z = clamp(1.0 / max(tap.x, 1e-4), 0.1, 150.0);
  return vec2f(z, tap.y);
}

fn decodeDepthFast(depthTex: texture_2d<f32>, uv: vec2f, dp: DepthParams) -> vec2f {
  return decodeDepthFastDims(depthTex, uv, vec2i(textureDimensions(depthTex)), dp);
}

fn unprojectPos(uv: vec2f, z: f32, texSize: vec2f, fPxNorm: f32) -> vec3f {
  let maxDim = max(texSize.x, texSize.y);
  let fPx = max(16.0, fPxNorm * maxDim);
  let xy = (uv - vec2f(0.5)) * texSize * (z / fPx);
  return vec3f(xy, z);
}

fn reconstructPosNormal(depthTex: texture_2d<f32>, uv: vec2f, z0: f32, texSize: vec2f, dp: DepthParams) -> vec3f {
  let dims = max(vec2f(16.0), texSize);
  let dDims = vec2i(textureDimensions(depthTex));
  let s1 = vec2f(1.8) / dims;
  let s2 = vec2f(4.2) / dims;
  let zL = decodeDepthFastDims(depthTex, uv - vec2f(s1.x, 0.0), dDims, dp).x;
  let zR = decodeDepthFastDims(depthTex, uv + vec2f(s1.x, 0.0), dDims, dp).x;
  let zU = decodeDepthFastDims(depthTex, uv - vec2f(0.0, s1.y), dDims, dp).x;
  let zD = decodeDepthFastDims(depthTex, uv + vec2f(0.0, s1.y), dDims, dp).x;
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
  let zL2 = decodeDepthFastDims(depthTex, uv - vec2f(s2.x, 0.0), dDims, dp).x;
  let zR2 = decodeDepthFastDims(depthTex, uv + vec2f(s2.x, 0.0), dDims, dp).x;
  let zU2 = decodeDepthFastDims(depthTex, uv - vec2f(0.0, s2.y), dDims, dp).x;
  let zD2 = decodeDepthFastDims(depthTex, uv + vec2f(0.0, s2.y), dDims, dp).x;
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
  let dDims = vec2i(textureDimensions(depthTex));
  var occ = 0.0;
  let offsets = array<vec2f, 4>(
    vec2f( stepUv.x,  stepUv.y), vec2f(-stepUv.x,  stepUv.y),
    vec2f( stepUv.x, -stepUv.y), vec2f(-stepUv.x, -stepUv.y)
  );
  let range = min(0.32, max(0.08, zCenter * 0.09));
  for (var i: i32 = 0; i < 4; i++) {
    let zTap = decodeDepthFastDims(depthTex, uv + offsets[i], dDims, dp).x;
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
  let dDims = vec2i(textureDimensions(depthTex));
  var shadowSum = 0.0;
  var weightSum = 0.0;
  for (var s: i32 = 1; s <= 12; s++) {
    let frac = (f32(s) - 0.35 + ign * 0.65) * (1.0 / 12.6);
    let sUv = mix(dTuv, lightTexUv, frac);
    let zRay = mix(zScene, lightZ, frac);
    let zTap = decodeDepthFastDims(depthTex, sUv, dDims, dp).x;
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
  let dollyFactor = clamp((cam.z - 1.0) * 12.5, 0.0, 1.0);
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

// Front-to-back 24-step linear + 5-step binary-refinement heightfield ray-march for crisp, rigid 2.5D parallax
// paired with smooth disocclusion detection and perspective-correct clean-background plane projection.
fn parallaxContainUv(
  camUv: vec2f,
  res: vec2f,
  texSize: vec2f,
  depthTex: texture_2d<f32>,
  bgTex: texture_2d<f32>,
  dp: DepthParams,
  cam: vec4f
) -> ParallaxHit {
  let rawBase = containUvRaw(camUv, res, texSize);
  let insideOverscan = select(0.0, 1.0, rawBase.x >= -0.055 && rawBase.x <= 1.055 && rawBase.y >= -0.055 && rawBase.y <= 1.055);
  let baseUv = mirrorClampUv(rawBase.xy);
  let strength = dp.depthStrength * dp.parallaxScale;
  if (dp.hasDepth <= 0.5 || strength <= 0.01 || insideOverscan <= 0.5) {
    return ParallaxHit(baseUv, baseUv, rawBase.z, 0.0, 0.0);
  }
  let ptrPan = u.pointerExtra.xy * 0.014;
  let panVec = -cam.xy * 0.50 + ptrPan;
  let dolly = cam.z - 1.0;
  let radial = (baseUv - dp.subjectUv) * (dolly * 0.26);
  var viewShift = (panVec - radial) * strength;
  let shiftLen = length(viewShift);
  if (shiftLen <= 0.0003) {
    return ParallaxHit(baseUv, baseUv, rawBase.z, 0.0, 0.0);
  }
  let maxShift = 0.0145 * strength;
  if (shiftLen > maxShift) {
    viewShift = viewShift * (maxShift / shiftLen);
  }
  let clampedLen = length(viewShift);

  let dDims = vec2i(textureDimensions(depthTex));
  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  let dPivot = clamp((1.0 / max(dp.subjectZ, 0.25) - dp.invMin) / invSpan, 0.08, 0.92);

  // March front-to-back from d = 1.0 (near) down to d = 0.0 (far) with sub-pixel resolution.
  var prevD = 1.0;
  var prevUv = mirrorClampUv(baseUv + viewShift * (1.0 - dPivot));
  var hit = decodeNormInvDepthFast(depthTex, prevUv, dDims) >= prevD;
  var hiD = prevD;
  var loD = 0.0;

  if (!hit) {
    for (var s: i32 = 1; s <= 24; s++) {
      let curD = 1.0 - f32(s) * (1.0 / 24.0);
      let curUv = mirrorClampUv(baseUv + viewShift * (curD - dPivot));
      if (decodeNormInvDepthFast(depthTex, curUv, dDims) >= curD) {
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
      if (decodeNormInvDepthFast(depthTex, midUv, dDims) >= midD) {
        bD = midD;
      } else {
        aD = midD;
      }
    }
    finalD = 0.5 * (aD + bD);
  }
  let pUv = mirrorClampUv(baseUv + viewShift * (finalD - dPivot));

  // Detect disoccluded side-walls, stretched ramps, and retreating silhouette fringes smoothly with zero speckles.
  let rayDir = viewShift / max(1e-6, clampedLen);
  let texel = vec2f(1.0) / max(vec2f(64.0), texSize);
  let texelStep = length(rayDir * texel);
  let p1 = rayDir * max(texelStep * 1.5, clampedLen * 0.08);
  let p2 = rayDir * max(texelStep * 3.5, clampedLen * 0.22);
  let p3 = rayDir * max(texelStep * 5.5, clampedLen * 0.34);
  let dHit = decodeNormInvDepthFast(depthTex, pUv, dDims);
  let dBeforeNear = min(
    decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv + p1), dDims),
    decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv + p2), dDims)
  );
  let dBefore = min(dBeforeNear, decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv + p3), dDims));
  let dAfter = max(
    dHit,
    max(
      decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - p1), dDims),
      decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - p2), dDims)
    )
  );
  let cliff = dAfter - dBefore;
  let gapOpenPx = (clampedLen * max(0.0, cliff)) / max(1e-6, texelStep);
  let motionActive = smoothstep(0.45, 1.8, gapOpenPx);

  // 1) Direct cliff / stretched side-wall hit & immediate retreating-edge transition:
  //    stays at 1.0 all the way through the bottom of the cliff so dark foreground edges never speckle onto background.
  let cliffW = smoothstep(0.055, 0.115, cliff);
  let belowFg = smoothstep(0.004, 0.026, dAfter - finalD);
  let wallDisocc = cliffW * belowFg * motionActive;

  // 2) Retreating-silhouette halo feather (3-6px outside a disoccluding edge): smoothly crossfade into clean
  //    inpainted background so wispy backlit hair or anti-aliased edge halos never stay detached on the background.
  let f1 = rayDir * (texelStep * 2.2);
  let f2 = rayDir * (texelStep * 4.5);
  let f3 = rayDir * (texelStep * 6.5);
  let dAheadNear = max(
    decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - f1), dDims),
    decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - f2), dDims)
  );
  let dAhead = max(dAheadNear, decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - f3), dDims));
  let aheadJump = dAhead - finalD;
  let aheadGapPx = (clampedLen * max(0.0, aheadJump)) / max(1e-6, texelStep);
  // Stronger near the cliff (f1/f2), softer fade at outer halo (f3) for a seamless blend.
  let nearHalo = smoothstep(0.065, 0.13, dAheadNear - finalD);
  let farHalo = smoothstep(0.085, 0.16, aheadJump) * 0.65;
  let fringeDisocc = max(nearHalo, farHalo) * smoothstep(1.2, 3.8, aheadGapPx);

  let disocc = clamp(max(wallDisocc, fringeDisocc), 0.0, 1.0);

  var dBg = dBeforeNear;
  var bgUv = pUv;
  if (disocc > 0.001) {
    let bgInfo = textureSampleLevel(bgTex, texSampler, pUv, 0.0);
    if (bgInfo.a > 0.003) {
      let dBgTex = clamp((bgInfo.a * 255.0 - 1.0) * (1.0 / 254.0), 0.0, 1.0);
      dBg = select(dBeforeNear, dBgTex, dBgTex < finalD + 0.03);
      bgUv = mirrorClampUv(baseUv + viewShift * (dBg - dPivot));
    } else {
      // Fallback when clean background layer is unavailable: reflect smoothly into clean background at 1:1 scale.
      let stride = rayDir * max(texelStep * 2.0, clampedLen * 0.14);
      var cleanEdge = mirrorClampUv(pUv + p2);
      for (var k: i32 = 1; k <= 6; k++) {
        let testUv = mirrorClampUv(pUv + stride * f32(k));
        if (decodeNormInvDepthFast(depthTex, testUv, dDims) <= dBefore + 0.04) {
          cleanEdge = testUv;
          break;
        }
      }
      let planeUv = baseUv + viewShift * (dBefore - dPivot);
      let gapDist = max(0.0, dot(planeUv - cleanEdge, -rayDir));
      bgUv = mirrorClampUv(cleanEdge + rayDir * (texelStep * 2.5 + gapDist));
      dBg = dBefore;
    }
  }

  return ParallaxHit(pUv, bgUv, rawBase.z, disocc, dBg);
}

fn resolveParallaxSample(
  worldUv: vec2f,
  res: vec2f,
  texSize: vec2f,
  depthTex: texture_2d<f32>,
  bgTex: texture_2d<f32>,
  dp: DepthParams,
  cam: vec4f
) -> ParallaxSample {
  let hit = parallaxContainUv(worldUv, res, texSize, depthTex, bgTex, dp, cam);
  let effUv = mix(hit.tuv, hit.bgUv, step(0.5, hit.disocc));
  var zScene = dp.subjectZ;
  var skyScene = 0.0;
  if (hit.inside > 0.5 && dp.hasDepth > 0.5 && dp.depthStrength > 0.01) {
    let info = sampleDepthInfo(depthTex, hit.tuv, dp);
    zScene = info.x;
    skyScene = info.w;
    if (hit.disocc > 0.001) {
      let invSpan = max(1e-4, dp.invMax - dp.invMin);
      let zBg = clamp(1.0 / max(dp.invMin + hit.dBg * invSpan, 1e-4), 0.1, 150.0);
      zScene = mix(zScene, zBg, hit.disocc);
    }
  }
  return ParallaxSample(effUv, hit.inside, zScene, skyScene, true);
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
`;

const WGSL_PARTICLES_AND_OPTICS = /* wgsl */ `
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
  let cur = vec2f(uv.x * aspect, uv.y) * grid + vec2f(0.0, -t * speedY);
  let baseCell = floor(cur);
  var acc = 0.0;
  var tint = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy++) {
    for (var dx: i32 = -1; dx <= 1; dx++) {
      let cell = baseCell + vec2f(f32(dx), f32(dy));
      let rnd = hash22(cell);
      if (rnd.x > 0.38) {
        let phase = rnd.y * 6.2831;
        let offset = vec2f(
          0.5 + sin(t * 0.9 + phase) * sway * 0.35,
          0.5 + (rnd.x - 0.5) * 0.55
        );
        let d = length(cur - (cell + offset));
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
        let rel = p - (cell + vec2f(0.5) + sway);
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
          out = blendOver(out, baseRgb * (0.82 + 0.22 * tumble), petalA);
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
        let d = length(p - (cell + vec2f(0.5) + drift));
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
    let wX = sin(sceneUv.y * 9.5 + t * 1.35) * 0.0032 + (fbm3(auv * 2.8 + vec2f(t * 0.22, -t * 0.16)) - 0.5) * 0.0025;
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
    let depthSpan = max(2.5, mix(dp.zP50, dp.zP90, 0.55) - dp.zP10);
    let optDepth = clamp(max(0.0, zScene - dp.zP10) / depthSpan, 0.0, 2.2);
    let transmittance = exp(-vec3f(0.55, 0.19, 0.07) * optDepth);
    let inscatter = vec3f(0.03, 0.26, 0.40) * (vec3f(1.0) - transmittance) * 0.55;
    rgb = mix(rgb, rgb * transmittance + inscatter, dp.depthStrength * 0.78 * w);
  }
  if (light == 4u) {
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
  bgTex: texture_2d<f32>,
  dp: DepthParams,
  cam: vec4f,
  angleRad: f32,
  cachedPx: ParallaxSample
) -> vec3f {
  let probeAmt = clamp(u.pointerParams.z, 0.0, 1.0);
  if (probeAmt <= 0.01 || u.pointerParams.w < 0.5 || u.pointerParams.w > 1.5) {
    return rgb_in;
  }
  let aspect = res.x / max(1.0, res.y);
  let ptrUv = u.pointerParams.xy;
  let dist2D = length((screenUv - ptrUv) * vec2f(aspect, 1.0));
  let ds = select(0.0, dp.depthStrength, dp.hasDepth > 0.5);
  var rgb = rgb_in;

  if (ds > 0.01) {
    var px = cachedPx;
    if (!px.valid) {
      let worldUv = cameraUv(screenUv, cam, angleRad, aspect, dp);
      px = resolveParallaxSample(worldUv, res, texSize, depthTex, bgTex, dp, cam);
    }
    if (px.inside > 0.5) {
      let dTuv = px.tuv;
      var zScene = px.zScene;
      if (zScene <= 0.0) {
        zScene = decodeDepthFast(depthTex, dTuv, dp).x;
      }
      let pos = unprojectPos(dTuv, zScene, texSize, dp.fPxNorm);
      let normal = reconstructPosNormal(depthTex, dTuv, zScene, texSize, dp);
      let ao = computeDepthAO(depthTex, dTuv, zScene, texSize, dp);

      let ptrTexUv = containUv(cameraUv(ptrUv, cam, angleRad, aspect, dp), res, texSize).xy;
      let sampledPtrZ = decodeDepthFast(depthTex, ptrTexUv, dp).x;
      let rawPtrZ = select(sampledPtrZ, u.pointerExtra.z, u.pointerExtra.z > 0.08);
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
// Returns both the shaded color and an undistorted ParallaxSample (when distortion is zero) so downstream passes skip redundant ray-marches.
fn sampleScene(
  tex: texture_2d<f32>,
  depthTex: texture_2d<f32>,
  bgTex: texture_2d<f32>,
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
) -> SceneResult {
  let aspect = res.x / max(1.0, res.y);
  let frameMask = containUvRaw(uv, res, texSize).z;
  let camUv = cameraUv(uv, cam, angleRad, aspect, dp);
  let dist = computeDistortion(camUv, aspect, t, cueT, lightCueT, atmo, light, cam.w, shotSeed);
  let warpedUv = camUv + dist.xy;
  let mapped = parallaxContainUv(warpedUv, res, texSize, depthTex, bgTex, dp, cam);
  let tuv = mapped.tuv;
  let inside = select(mapped.inside, frameMask, cam.z >= 0.999);

  let radial = (uv - vec2f(0.5)) * dist.z;
  var rgb = textureSampleLevel(tex, texSampler, tuv, 0.0).rgb;
  if (dist.z > 0.0001) {
    rgb.r = textureSampleLevel(tex, texSampler, mirrorClampUv(tuv + radial), 0.0).r;
    rgb.b = textureSampleLevel(tex, texSampler, mirrorClampUv(tuv - radial), 0.0).b;
  }

  var useBgForDof = false;
  if (mapped.disocc > 0.001) {
    let bgSample = textureSampleLevel(bgTex, texSampler, mapped.bgUv, 0.0);
    var bgRgb = bgSample.rgb;
    if (bgSample.a > 0.003) {
      useBgForDof = mapped.disocc > 0.5;
      if (dist.z > 0.0001) {
        bgRgb.r = textureSampleLevel(bgTex, texSampler, mirrorClampUv(mapped.bgUv + radial), 0.0).r;
        bgRgb.b = textureSampleLevel(bgTex, texSampler, mirrorClampUv(mapped.bgUv - radial), 0.0).b;
      }
    } else {
      bgRgb = textureSampleLevel(tex, texSampler, mapped.bgUv, 0.0).rgb;
      if (dist.z > 0.0001) {
        bgRgb.r = textureSampleLevel(tex, texSampler, mirrorClampUv(mapped.bgUv + radial), 0.0).r;
        bgRgb.b = textureSampleLevel(tex, texSampler, mirrorClampUv(mapped.bgUv - radial), 0.0).b;
      }
    }
    rgb = mix(rgb, bgRgb, mapped.disocc);
  }

  let hasDepth = dp.hasDepth > 0.5 && dp.depthStrength > 0.01;
  var zCenter = dp.subjectZ;
  var skyCenter = 0.0;
  let depthDims = vec2i(textureDimensions(depthTex));
  if (hasDepth && inside > 0.0) {
    let tap = decodeDepthFastDims(depthTex, tuv, depthDims, dp);
    zCenter = tap.x;
    skyCenter = tap.y;
    if (mapped.disocc > 0.001) {
      let invSpan = max(1e-4, dp.invMax - dp.invMin);
      let zBg = clamp(1.0 / max(dp.invMin + mapped.dBg * invSpan, 1e-4), 0.1, 150.0);
      zCenter = mix(zCenter, zBg, mapped.disocc);
    }
  }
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
    let dofBaseUv = select(tuv, mapped.bgUv, useBgForDof);
    if (opticalDof) {
      let fullDof = camBlur > 0.001 || rackActive > 0.5 || dp.focusZ > 0.0;
      let blurAmt = clamp(camBlur, 0.0, 1.0);
      let zFocus = mix(select(dp.subjectZ, dp.focusZ, dp.focusZ > 0.0), dp.rackStartZ, blurAmt);
      let invC = 1.0 / max(zCenter, 0.1);
      let invF = 1.0 / max(zFocus, 0.1);
      let invSpread = max(0.08, (dp.invMax - dp.invMin) * 0.42);
      var coc = clamp(abs(invC - invF) / invSpread, 0.0, 1.0) * dp.depthStrength;
      if (!fullDof) {
        coc *= dollyDofAmt * smoothstep(dp.subjectZ * 1.15, max(dp.zP90, dp.subjectZ * 1.2), zCenter);
      }
      let dofRadius = texel * coc * mix(12.0, 20.5, blurAmt);
      let centerFocused = coc < 0.18;
      var dofSum = vec3f(0.0);
      var dofWeight = 0.0001;
      for (var i: i32 = 0; i < 16; i++) {
        let sUv = mirrorClampUv(dofBaseUv + vogel[i] * dofRadius);
        var tapRgb: vec3f;
        var tapZ: f32;
        if (useBgForDof) {
          let bgTap = textureSampleLevel(bgTex, texSampler, sUv, 0.0);
          tapRgb = select(textureSampleLevel(tex, texSampler, sUv, 0.0).rgb, bgTap.rgb, bgTap.a > 0.003);
          tapZ = zCenter;
        } else {
          tapRgb = textureSampleLevel(tex, texSampler, sUv, 0.0).rgb;
          tapZ = decodeDepthFastDims(depthTex, sUv, depthDims, dp).x;
        }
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
        let sUv = mirrorClampUv(dofBaseUv + vogel[i] * maxRadius);
        if (useBgForDof) {
          let bgTap = textureSampleLevel(bgTex, texSampler, sUv, 0.0);
          blur += select(textureSampleLevel(tex, texSampler, sUv, 0.0).rgb, bgTap.rgb, bgTap.a > 0.003);
        } else {
          blur += textureSampleLevel(tex, texSampler, sUv, 0.0).rgb;
        }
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

  let undistorted = abs(dist.x) + abs(dist.y) < 1e-6;
  let effUv = mix(tuv, mapped.bgUv, step(0.5, mapped.disocc));
  // Pass zScene = zCenter on disoccluded pixels so downstream layers use the revealed background depth,
  // and 0.0 elsewhere so renderLayer performs bilinear sampleDepthInfo only when an effect needs volumetric depth.
  let cachedZ = select(0.0, zCenter, mapped.disocc > 0.001);
  let px = ParallaxSample(effUv, mapped.inside, cachedZ, skyCenter, undistorted);
  return SceneResult(vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)) * inside, inside), px);
}
`;

const WGSL_LAYER_RENDERER = /* wgsl */ `
// Render one shot's procedural atmosphere + lighting layer into separate occlusion-over and emissive-screen components.
// Reuses cachedPx when provided and computes surface normals at most once even when both atmosphere and lighting need them.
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
  bgTex: texture_2d<f32>,
  texSize: vec2f,
  dp: DepthParams,
  layerAnchor: vec4f,
  maskMode: f32,
  hasMask: bool,
  cachedPx: ParallaxSample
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
    if (cachedPx.valid) {
      dTuv = cachedPx.tuv;
      dInside = cachedPx.inside;
      if (dInside > 0.5) {
        if (cachedPx.zScene > 0.0) {
          zScene = cachedPx.zScene;
          skyScene = cachedPx.skyScene;
        } else {
          let info = sampleDepthInfo(depthTex, dTuv, dp);
          zScene = info.x;
          skyScene = info.w;
        }
      }
    } else {
      let px = resolveParallaxSample(worldUv, res, texSize, depthTex, bgTex, dp, cam);
      dTuv = px.tuv;
      dInside = px.inside;
      zScene = px.zScene;
      skyScene = px.skyScene;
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

  // Lazy normal cache shared between atmosphere (rain/underwater) and lighting (warm_glow/flicker/moonlight/lightning/flash/spotlight).
  var normalCached = vec3f(0.0, 0.0, -1.0);
  var hasNormal = false;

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
      normalCached = reconstructPosNormal(depthTex, dTuv, zScene, texSize, dp);
      hasNormal = true;
      let upFace = smoothstep(0.42, 0.82, -normalCached.y) * (1.0 - smoothstep(0.25, 0.75, skyScene));
      let distFade = exp(-max(0.0, zScene - dp.zP10) / max(4.0, dp.zP90 * 0.85));
      let splash = rainSplashLayer(dTuv, aspect, t) * upFace * distFade * ds;
      let wetRim = pow(1.0 - abs(normalCached.z), 2.0) * upFace * 0.09 * distFade * ds;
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
    let phase = 0.55 + 0.45 * invSmooth(0.0, 1.15, dist / max(0.8, aspect * 0.85));
    let cone = smoothstep(0.06, 0.48, max(0.24, sin(angle))) * invSmooth(0.04, 1.85, dist / max(1.0, aspect * 0.85));
    let baseShafts = (smoothstep(0.36, 0.82, r1) * 0.72 + smoothstep(0.44, 0.88, r2) * 0.36) * cone * phase;
    var shafts = baseShafts;
    var rayTrans = 1.0;
    if (useD) {
      let dDims = vec2i(textureDimensions(depthTex));
      var occAccum = 0.0;
      let startTexUv = containUv(skyOrigin, res, texSize).xy;
      let zFarMid = mix(dp.zP50, dp.zP90, 0.5);
      let skyThresh = max(zFarMid * 0.92, dp.subjectZ * 1.22);
      let samCastShadow = hasMask && maskMode >= 1.5;
      for (var s: i32 = 1; s <= 16; s++) {
        let frac = (f32(s) - 0.5 + ign * 0.85) * (1.0 / 16.5);
        let rayUv = mix(dTuv, startTexUv, frac);
        let rayTap = decodeDepthFastDims(depthTex, rayUv, dDims, dp);
        var passOpen = max(rayTap.y, smoothstep(skyThresh * 0.62, skyThresh * 1.12, rayTap.x));
        if (samCastShadow) {
          let mOcc = textureSampleLevel(maskTex, texSampler, rayUv, 0.0).a;
          passOpen *= (1.0 - mOcc * 0.88);
        }
        occAccum += passOpen;
      }
      rayTrans = occAccum * (1.0 / 16.0);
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
      normalCached = reconstructPosNormal(depthTex, dTuv, zScene, texSize, dp);
      hasNormal = true;
      let upMask = mix(0.28, 1.0, clamp(-normalCached.y, 0.0, 1.0));
      let shallowFade = exp(-max(0.0, zScene - dp.zP10) / max(4.0, dp.zP90 * 0.9));
      causticUv = mix(causticUv, vec2f(pos.x, pos.z * 0.65) * (1.8 / max(1.0, dp.zP50 * 0.35)), ds * 0.55);
      causticWeight *= mix(1.0, upMask * (0.42 + 0.85 * shallowFade), ds);
      let absT = 1.0 - exp(-0.92 * max(0.0, zScene - dp.zP10) / max(3.0, mix(dp.zP50, dp.zP90, 0.5)));
      over = blendOver(over, vec3f(0.03, 0.28, 0.44), absT * ds * 0.36);
    }
    let c1R = fbm3(causticUv + vec2f(t * 0.16 + 0.06, -t * 0.11));
    let c2R = fbm3(causticUv * 1.1 + vec2f(-t * 0.14 + 0.06, t * 0.18));
    let c1G = fbm3(causticUv + vec2f(t * 0.16, -t * 0.11));
    let c2G = fbm3(causticUv * 1.1 + vec2f(-t * 0.14, t * 0.18));
    let c1B = fbm3(causticUv + vec2f(t * 0.16 - 0.06, -t * 0.11));
    let c2B = fbm3(causticUv * 1.1 + vec2f(-t * 0.14 - 0.06, t * 0.18));
    let ridgeRgb = vec3f(
      pow(clamp(1.0 - abs(c1R - c2R) * 2.6, 0.0, 1.0), 3.0),
      pow(clamp(1.0 - abs(c1G - c2G) * 2.6, 0.0, 1.0), 3.0),
      pow(clamp(1.0 - abs(c1B - c2B) * 2.6, 0.0, 1.0), 3.0)
    );
    scr = addScreen(scr, ridgeRgb * vec3f(0.45, 0.92, 1.05), causticWeight);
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
      if (!hasNormal) {
        normalCached = reconstructPosNormal(depthTex, dTuv, zScene, texSize, dp);
        hasNormal = true;
      }
      let n = normalCached;
      let boltTexUv = containUv(skyAnchor, res, texSize).xy;
      let boltPos = unprojectPos(boltTexUv, max(dp.zP90, dp.subjectZ * 2.2), texSize, dp.fPxNorm);
      let lDir = normalize(boltPos - pos);
      let dirLit = max(0.0, dot(n, lDir));
      let fresnel = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.4);
      let topRim = clamp(-n.y, 0.0, 1.0) * 0.55 + fresnel * 0.55 + dirLit * 0.65;
      let skyBoost = mix(0.32, 1.35, max(skyScene, smoothstep(dp.subjectZ, max(dp.zP90, dp.subjectZ + 0.001), zScene)));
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
      if (!hasNormal) {
        normalCached = reconstructPosNormal(depthTex, dTuv, zScene, texSize, dp);
        hasNormal = true;
      }
      let n = normalCached;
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
      if (!hasNormal) {
        normalCached = reconstructPosNormal(depthTex, dTuv, zScene, texSize, dp);
        hasNormal = true;
      }
      let normal = normalCached;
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
      if (!hasNormal) {
        normalCached = reconstructPosNormal(depthTex, dTuv, zScene, texSize, dp);
        hasNormal = true;
      }
      let n = normalCached;
      let skyDirVec = normalize(vec3f((dp.skyDir.x - 0.5) * 1.6, -(0.65 - dp.skyDir.y), 0.75));
      let moonDiff = max(0.0, dot(n, skyDirVec));
      let moonRim = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.3) * clamp(-n.y * 0.65 + 0.45, 0.0, 1.0);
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
      if (!hasNormal) {
        normalCached = reconstructPosNormal(depthTex, dTuv, zScene, texSize, dp);
        hasNormal = true;
      }
      let n = normalCached;
      let topCatch = 0.65 + 0.35 * clamp(-n.y * 0.70 - n.z * 0.50, 0.0, 1.0);
      let spotTexUv = containUv(vec2f(swayX, 0.04), res, texSize).xy;
      let spotShadow = mix(1.0, sampleSoftShadow(depthTex, dTuv, zScene, spotTexUv, max(0.35, targetZ * 0.88), dp, ign), 0.55 * ds);
      rimCatch = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.2) * clamp(-n.y + 0.35, 0.0, 1.0) * zPool * lit * spotShadow;
      lit *= mix(1.0, (0.38 + 0.62 * zPool) * topCatch * spotShadow, ds * 0.85);
      let coneVis = particleVis(zScene, targetZ * 0.92, dp);
      let hazeNoise = 0.72 + 0.28 * fbm(wAuv * 3.0 + vec2f(0.0, -t * 0.07));
      let dustMotes = particleDots(uvMid, aspect, t * 0.75, 13.5, -0.05, 0.45, 0.07, 2.1).x;
      volDust = beam * coneVis * (hazeNoise * 0.11 + dustMotes * 0.16) * ds;
      relight += vec3f(1.04, 0.94, 0.76) * ((lit * 0.40 + rimCatch * 0.48) * ds);
    }
    let shade = 1.0 - lit;
    ambient *= mix(vec3f(1.0), vec3f(0.36, 0.40, 0.50), shade * 0.82);
    over = blendOver(over, vec3f(0.015, 0.022, 0.042), shade * 0.24);
    scr = addScreen(scr, vec3f(1.0, 0.94, 0.80), clamp(lit * 0.10 + volDust + rimCatch * 0.14, 0.0, 0.36));
  }

  return LayerOut(vec4f(over.rgb, clamp(over.a, 0.0, 1.0)), scr, relight, ambient);
}

fn applyLayerToBase(base: vec4f, lo: LayerOut, weight: f32) -> vec4f {
  let w = clamp(weight, 0.0, 1.0);
  var rgb = base.rgb * mix(vec3f(1.0), lo.ambient, w);
  let litBoost = base.rgb * lo.relight * w;
  let boostPeak = max(litBoost.r, max(litBoost.g, litBoost.b));
  if (boostPeak > 0.001) {
    let rawLit = rgb + litBoost;
    let knee = 0.92;
    let softLit = min(rawLit, vec3f(knee)) + (vec3f(1.0) - vec3f(knee)) * tanh(max(vec3f(0.0), rawLit - vec3f(knee)) / (1.0 - knee));
    rgb = max(rgb, softLit);
  }
  let overA = clamp(lo.over.a * w, 0.0, 1.0);
  rgb = lo.over.rgb * w + rgb * (1.0 - overA);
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
`;

const WGSL_ENTRY_POINTS = /* wgsl */ `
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
    let backRes = sampleScene(
      backTex, backDepthTex, backBgTex, u.texSizes.xy, uv, res, u.backCam, backCamAngle, backCamBlur, backRackActive,
      backT, backCueT, backLightCueT, backAtmo, backLight, backShotSeed, backDp, true
    );
    let frontRes = sampleScene(
      frontTex, frontDepthTex, frontBgTex, u.texSizes.zw, uv, res, u.cam, camAngle, camBlur, rackActive,
      t, cueT, lightCueT, atmo, light, shotSeed, frontDp, true
    );
    let backLayer = renderLayer(
      uv, res, backT, backCueT, backLightCueT, backAtmo, backLight, u.backCam, backCamAngle,
      backShotSeed, true, backDepthTex, backBgTex, u.texSizes.xy, backDp, vec4f(0.0), 0.0, false, backRes.px
    );
    let frontLayer = renderLayer(
      uv, res, t, cueT, lightCueT, atmo, light, u.cam, camAngle,
      shotSeed, true, frontDepthTex, frontBgTex, u.texSizes.zw, frontDp, u.layerAnchor, 0.0, false, frontRes.px
    );
    let compBackRgb = applyCursorLight(
      applyLayerToBase(backRes.color, backLayer, 1.0).rgb, uv, res, u.texSizes.xy, backDepthTex, backBgTex, backDp, u.backCam, backCamAngle, backRes.px
    );
    let compFrontRgb = applyCursorLight(
      applyLayerToBase(frontRes.color, frontLayer, 1.0).rgb, uv, res, u.texSizes.zw, frontDepthTex, frontBgTex, frontDp, u.cam, camAngle, frontRes.px
    );
    return mix(vec4f(compBackRgb, 1.0), vec4f(compFrontRgb, 1.0), fadeMix);
  }

  if (hasBaseTex) {
    let baseRes = sampleScene(
      backTex, backDepthTex, backBgTex, u.texSizes.xy, uv, res, u.cam, camAngle, camBlur, rackActive,
      t, cueT, lightCueT, atmo, light, shotSeed, frontDp, true
    );
    let frontLayer = renderLayer(
      uv, res, t, cueT, lightCueT, atmo, light, u.cam, camAngle,
      shotSeed, true, backDepthTex, backBgTex, u.texSizes.xy, frontDp, u.layerAnchor, 0.0, false, baseRes.px
    );
    let litRgb = applyCursorLight(
      applyLayerToBase(baseRes.color, frontLayer, 1.0).rgb, uv, res, u.texSizes.xy, backDepthTex, backBgTex, frontDp, u.cam, camAngle, baseRes.px
    );
    return vec4f(litRgb, 1.0);
  }

  let noPx = emptyParallax(frontDp);
  let frontLayer = renderLayer(
    uv, res, t, cueT, lightCueT, atmo, light, u.cam, camAngle,
    shotSeed, false, backDepthTex, backBgTex, u.texSizes.xy, frontDp, u.layerAnchor, 0.0, false, noPx
  );
  let frontOverlay = flattenLayerOverlay(frontLayer);
  if (fadeMix < 1.0) {
    let backDp = backDepthParams();
    let backLayer = renderLayer(
      uv, res, backT, backCueT, backLightCueT, backAtmo, backLight, u.backCam, backCamAngle,
      backShotSeed, false, backDepthTex, backBgTex, u.texSizes.xy, backDp, vec4f(0.0), 0.0, false, emptyParallax(backDp)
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
    backTex, backDepthTex, backBgTex, u.texSizes.xy, in.uv, res, u.cam, u.camExtra.x, u.camExtra.y, u.cueParams.z,
    t, max(0.0, u.cueParams.x), u.lightningParams.x, 0u, 0u, u.mixParams.y, dp, false
  ).color;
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
  // Compute parallax UV and surface depth once per layer pass and share with renderLayer.
  let px = resolveParallaxSample(camUv, res, u.texSizes.xy, backDepthTex, backBgTex, dp, u.cam);
  let tuv = px.tuv;
  let inside = max(px.inside, dst.a);

  let intensity = clamp(u.layerParams.x, 0.0, 1.0);
  let maskMode = u.layerParams.y;
  let maskRefZ = u.layerParams.z;
  let hasMask = u.layerParams.w > 0.5;
  let hasDepth = dp.hasDepth > 0.5 && dp.depthStrength > 0.01 && inside > 0.5;
  let zScene = select(dp.subjectZ, px.zScene, hasDepth);

  var maskW = 1.0;
  if (maskMode > 0.5) {
    let rawMask = select(0.0, textureSampleLevel(maskTex, texSampler, tuv, 0.0).a * inside, hasMask);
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
    true, backDepthTex, backBgTex, u.texSizes.xy, dp, u.layerAnchor, maskMode, hasMask, px
  );
  let composited = applyLayerToBase(vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)), max(inside, dst.a)), lo, weight);
  return vec4f(composited.rgb, max(composited.a, dst.a));
}

// Entry 4 (Unified SAM Layer Pass 3): Present single RT or cross-dissolve backRT -> frontRT + interactive 3D cursor light.
@fragment
fn fsComposite(in: VSOut) -> @location(0) vec4f {
  let res = u.timeParams.xy;
  let backSample = textureSampleLevel(backTex, texSampler, in.uv, 0.0);
  let frontDp = frontDepthParams();
  if (u.mixParams.w >= 1.5) {
    let frontSample = textureSampleLevel(frontTex, texSampler, in.uv, 0.0);
    let backDp = backDepthParams();
    let backLit = applyCursorLight(
      backSample.rgb, in.uv, res, u.texSizes.xy, backDepthTex, backBgTex, backDp, u.backCam, u.camExtra.z, emptyParallax(backDp)
    );
    let frontLit = applyCursorLight(
      frontSample.rgb, in.uv, res, u.texSizes.zw, frontDepthTex, frontBgTex, frontDp, u.cam, u.camExtra.x, emptyParallax(frontDp)
    );
    return vec4f(mix(backLit, frontLit, clamp(u.mixParams.x, 0.0, 1.0)), 1.0);
  }
  let lit = applyCursorLight(
    backSample.rgb, in.uv, res, u.texSizes.xy, backDepthTex, backBgTex, frontDp, u.cam, u.camExtra.x, emptyParallax(frontDp)
  );
  return vec4f(lit, 1.0);
}
`;

// One-time per-shot GPU prepass shaders for artifact-free 2.5D parallax:
// 1) fsRefineDepth: Color-guided silhouette snapping so fuzzy Depth Pro 2 ramps align tightly to RGB object edges.
// 2) fsBgSeed: Identifies clean background pixels while eroding a safety margin around foreground cliffs.
// 3) fsBgInpaint: Multi-scale depth-respecting background propagation + harmonic relaxation behind silhouettes.
export const WGSL_PREP = /* wgsl */ `
struct PrepUniforms {
  // x: stride (in target texels), y: mode (0 = fill, 1 = relax), z: reserved, w: reserved
  params: vec4f,
};

@group(0) @binding(0) var<uniform> p: PrepUniforms;
@group(0) @binding(1) var prepSampler: sampler;
@group(0) @binding(2) var texA: texture_2d<f32>;
@group(0) @binding(3) var texB: texture_2d<f32>;

struct VSOut {
  @builtin(position) pos: vec4f,
  @location(0) uv: vec2f,
};

@vertex
fn vsPrep(@builtin(vertex_index) idx: u32) -> VSOut {
  var pts = array<vec2f, 3>(
    vec2f(-1.0, -1.0),
    vec2f( 3.0, -1.0),
    vec2f(-1.0,  3.0)
  );
  let pt = pts[idx];
  var out: VSOut;
  out.pos = vec4f(pt, 0.0, 1.0);
  out.uv = vec2f(pt.x * 0.5 + 0.5, 0.5 - pt.y * 0.5);
  return out;
}

fn decodeDepthCoord(tex: texture_2d<f32>, c: vec2i, dims: vec2i) -> vec2f {
  let px = textureLoad(tex, clamp(c, vec2i(0), dims - vec2i(1)), 0);
  let q = round(px.r * 255.0) * 256.0 + round(px.g * 255.0);
  return vec2f(clamp(q * (1.0 / 65535.0), 0.0, 1.0), px.b);
}

fn decodeDepthUv(tex: texture_2d<f32>, uv: vec2f, dims: vec2i) -> f32 {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  return decodeDepthCoord(tex, c, dims).x;
}

fn encodeDepthOut(d: f32, sky: f32) -> vec4f {
  let q = clamp(round(clamp(d, 0.0, 1.0) * 65535.0), 0.0, 65535.0);
  let hi = floor(q * (1.0 / 256.0));
  let lo = q - hi * 256.0;
  return vec4f(hi * (1.0 / 255.0), lo * (1.0 / 255.0), clamp(sky, 0.0, 1.0), 1.0);
}

fn encodeBgAlpha(d: f32) -> f32 {
  return (1.0 + clamp(round(clamp(d, 0.0, 1.0) * 254.0), 0.0, 254.0)) * (1.0 / 255.0);
}

fn decodeBgAlpha(a: f32) -> f32 {
  return clamp((round(a * 255.0) - 1.0) * (1.0 / 254.0), 0.0, 1.0);
}

// Pass 1: Color-guided silhouette depth snapping (texA = still RGB, texB = raw RG8+sky depth).
@fragment
fn fsRefineDepth(in: VSOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(texB));
  let coord = clamp(vec2i(floor(in.uv * vec2f(dims))), vec2i(0), dims - vec2i(1));
  let rawPx = textureLoad(texB, coord, 0);
  let cTap = decodeDepthCoord(texB, coord, dims);
  let cD = cTap.x;
  let cSky = cTap.y;

  // Tight neighborhood range check preserves smooth surfaces (faces, walls, floors) bit-exact.
  let rTight = clamp(i32(round(f32(max(dims.x, dims.y)) / 320.0)), 2, 4);
  var tightMin = cD;
  var tightMax = cD;
  var tightOffsets = array<vec2i, 8>(
    vec2i(rTight, 0), vec2i(-rTight, 0), vec2i(0, rTight), vec2i(0, -rTight),
    vec2i(rTight, rTight), vec2i(-rTight, rTight), vec2i(rTight, -rTight), vec2i(-rTight, -rTight)
  );
  for (var i: i32 = 0; i < 8; i++) {
    let dN = decodeDepthCoord(texB, coord + tightOffsets[i], dims).x;
    tightMin = min(tightMin, dN);
    tightMax = max(tightMax, dN);
  }
  let tightSpan = tightMax - tightMin;
  if (tightSpan < 0.055) {
    return rawPx;
  }

  // Contiguous 5x5 inner window (1px stride, zero stair-stepping!) + 2 outer plateau rings covering wide Depth Pro 2 ramps.
  let rOuter = clamp(i32(round(f32(max(dims.x, dims.y)) / 95.0)), 6, 12);
  let rMid = max(3, rOuter / 2);
  var ringDirs = array<vec2i, 8>(
    vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1),
    vec2i(1, 1), vec2i(-1, 1), vec2i(1, -1), vec2i(-1, -1)
  );

  var winMin = tightMin;
  var winMax = tightMax;
  for (var dy: i32 = -2; dy <= 2; dy++) {
    for (var dx: i32 = -2; dx <= 2; dx++) {
      let dN = decodeDepthCoord(texB, coord + vec2i(dx, dy), dims).x;
      winMin = min(winMin, dN);
      winMax = max(winMax, dN);
    }
  }
  for (var i: i32 = 0; i < 8; i++) {
    let dM = decodeDepthCoord(texB, coord + ringDirs[i] * rMid, dims).x;
    let dO = decodeDepthCoord(texB, coord + ringDirs[i] * rOuter, dims).x;
    winMin = min(winMin, min(dM, dO));
    winMax = max(winMax, max(dM, dO));
  }
  let winSpan = winMax - winMin;
  if (winSpan < 0.06) {
    return rawPx;
  }

  let fgThresh = winMax - 0.14 * winSpan;
  let bgThresh = winMin + 0.14 * winSpan;
  let invDims = vec2f(1.0) / vec2f(dims);
  let cRgb = textureSampleLevel(texA, prepSampler, (vec2f(coord) + vec2f(0.5)) * invDims, 0.0).rgb;

  var minDistFg = 1e9;
  var bestFgD = winMax;
  var bestFgSky = cSky;
  var minDistBg = 1e9;
  var bestBgD = winMin;
  var bestBgSky = cSky;

  for (var dy: i32 = -2; dy <= 2; dy++) {
    for (var dx: i32 = -2; dx <= 2; dx++) {
      let qCoord = clamp(coord + vec2i(dx, dy), vec2i(0), dims - vec2i(1));
      let qTap = decodeDepthCoord(texB, qCoord, dims);
      if (qTap.x < fgThresh && qTap.x > bgThresh) {
        continue;
      }
      let qRgb = textureSampleLevel(texA, prepSampler, (vec2f(qCoord) + vec2f(0.5)) * invDims, 0.0).rgb;
      let dc = (cRgb - qRgb) * vec3f(0.85, 1.0, 0.72);
      let dist = length(dc) + 0.005 * length(vec2f(f32(dx), f32(dy)));
      if (qTap.x >= fgThresh && dist < minDistFg) {
        minDistFg = dist;
        bestFgD = qTap.x;
        bestFgSky = qTap.y;
      }
      if (qTap.x <= bgThresh && dist < minDistBg) {
        minDistBg = dist;
        bestBgD = qTap.x;
        bestBgSky = qTap.y;
      }
    }
  }
  for (var i: i32 = 0; i < 8; i++) {
    for (var ring: i32 = 0; ring < 2; ring++) {
      let rad = select(rMid, rOuter, ring == 1);
      let off = ringDirs[i] * rad;
      let qCoord = clamp(coord + off, vec2i(0), dims - vec2i(1));
      let qTap = decodeDepthCoord(texB, qCoord, dims);
      if (qTap.x < fgThresh && qTap.x > bgThresh) {
        continue;
      }
      let qRgb = textureSampleLevel(texA, prepSampler, (vec2f(qCoord) + vec2f(0.5)) * invDims, 0.0).rgb;
      let dc = (cRgb - qRgb) * vec3f(0.85, 1.0, 0.72);
      let dist = length(dc) + 0.005 * length(vec2f(f32(off.x), f32(off.y)));
      if (qTap.x >= fgThresh && dist < minDistFg) {
        minDistFg = dist;
        bestFgD = qTap.x;
        bestFgSky = qTap.y;
      }
      if (qTap.x <= bgThresh && dist < minDistBg) {
        minDistBg = dist;
        bestBgD = qTap.x;
        bestBgSky = qTap.y;
      }
    }
  }

  if (minDistFg > 1e8 || minDistBg > 1e8) {
    return rawPx;
  }

  let edgeStrength = smoothstep(0.055, 0.13, tightSpan);
  let margin = (minDistBg - minDistFg) / max(0.05, minDistBg + minDistFg);
  var outD = cD;
  var outSky = cSky;
  if (margin > 0.12) {
    let w = edgeStrength * smoothstep(0.12, 0.34, margin);
    outD = mix(cD, bestFgD, w);
    outSky = mix(cSky, bestFgSky, w);
  } else if (margin < -0.12) {
    let w = edgeStrength * smoothstep(0.12, 0.34, -margin);
    outD = mix(cD, bestBgD, w);
    outSky = mix(cSky, bestBgSky, w);
  }
  return encodeDepthOut(outD, outSky);
}

// Pass 2: Seed clean background pixels (texA = still RGB, texB = refined RG8+sky depth).
@fragment
fn fsBgSeed(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;
  let dDims = vec2i(textureDimensions(texB));
  let dTexel = vec2f(1.0) / vec2f(dDims);
  let maxDim = f32(max(dDims.x, dDims.y));
  let cD = decodeDepthUv(texB, uv, dDims);
  let cRgb = textureSampleLevel(texA, prepSampler, uv, 0.0).rgb;

  var dirs = array<vec2f, 8>(
    vec2f(1.0, 0.0), vec2f(-1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, -1.0),
    vec2f(0.7071, 0.7071), vec2f(-0.7071, 0.7071), vec2f(0.7071, -0.7071), vec2f(-0.7071, -0.7071)
  );

  // Eroded halo radius clears wispy backlit hair / anti-aliased edge bleed outside foreground cliffs.
  let rHalo = max(3.5, maxDim * 0.0058);
  let rMid = max(8.0, maxDim * 0.0105);
  let rFar = max(14.0, maxDim * 0.0185);

  var nearMaxD = cD;
  var minD = cD;
  var bgSupport: i32 = 0;

  for (var i: i32 = 0; i < 8; i++) {
    let dir = dirs[i];
    let dHalf = decodeDepthUv(texB, clamp(uv + dir * (rHalo * 0.5) * dTexel, vec2f(0.0), vec2f(1.0)), dDims);
    let dHalo = decodeDepthUv(texB, clamp(uv + dir * rHalo * dTexel, vec2f(0.0), vec2f(1.0)), dDims);
    let dMid = decodeDepthUv(texB, clamp(uv + dir * rMid * dTexel, vec2f(0.0), vec2f(1.0)), dDims);
    let dFar = decodeDepthUv(texB, clamp(uv + dir * rFar * dTexel, vec2f(0.0), vec2f(1.0)), dDims);
    nearMaxD = max(nearMaxD, max(dHalf, dHalo));
    minD = min(minD, min(min(dHalf, dHalo), min(dMid, dFar)));
    if (dMid <= cD + 0.035) {
      bgSupport += 1;
    }
  }

  let occludesDeeper = (cD - minD) > 0.06;
  let inFgHalo = (nearMaxD - cD) > 0.06 && bgSupport >= 2;
  if (occludesDeeper || inFgHalo) {
    return vec4f(0.0, 0.0, 0.0, 0.0);
  }
  return vec4f(cRgb, encodeBgAlpha(cD));
}

// Pass 3+: Multi-scale depth-respecting background propagation & fill-only harmonic relaxation
// (texA = current bgPing RGBA, texB = refined RG8+sky depth).
@fragment
fn fsBgInpaint(in: VSOut) -> @location(0) vec4f {
  let bgDims = vec2i(textureDimensions(texA));
  let dDims = vec2i(textureDimensions(texB));
  let coord = clamp(vec2i(floor(in.uv * vec2f(bgDims))), vec2i(0), bgDims - vec2i(1));
  let cur = textureLoad(texA, coord, 0);
  let uv = (vec2f(coord) + vec2f(0.5)) / vec2f(bgDims);
  let dOrig = decodeDepthUv(texB, uv, dDims);
  let s = max(1, i32(round(p.params.x)));

  var offsets = array<vec2i, 8>(
    vec2i(s, 0), vec2i(-s, 0), vec2i(0, s), vec2i(0, -s),
    vec2i(s, s), vec2i(-s, s), vec2i(s, -s), vec2i(-s, -s)
  );
  var dirWeights = array<f32, 8>(1.0, 1.0, 1.0, 1.0, 0.65, 0.65, 0.65, 0.65);

  // Relax pass: gently smooth only filled/halo pixels using same-layer clean background neighbors.
  if (p.params.y >= 0.5) {
    if (cur.a <= 0.002) {
      return cur;
    }
    let curD = decodeBgAlpha(cur.a);
    let rCheck = vec2f(2.0) / vec2f(bgDims);
    var maxNearOrig = dOrig;
    maxNearOrig = max(maxNearOrig, decodeDepthUv(texB, clamp(uv + vec2f(rCheck.x, 0.0), vec2f(0.0), vec2f(1.0)), dDims));
    maxNearOrig = max(maxNearOrig, decodeDepthUv(texB, clamp(uv - vec2f(rCheck.x, 0.0), vec2f(0.0), vec2f(1.0)), dDims));
    maxNearOrig = max(maxNearOrig, decodeDepthUv(texB, clamp(uv + vec2f(0.0, rCheck.y), vec2f(0.0), vec2f(1.0)), dDims));
    maxNearOrig = max(maxNearOrig, decodeDepthUv(texB, clamp(uv - vec2f(0.0, rCheck.y), vec2f(0.0), vec2f(1.0)), dDims));
    if ((dOrig - curD) < 0.03 && (maxNearOrig - curD) < 0.055) {
      return cur;
    }
    var rgbSum = cur.rgb * 1.5;
    var dSum = curD * 1.5;
    var wSum = 1.5;
    for (var i: i32 = 0; i < 8; i++) {
      let n = textureLoad(texA, clamp(coord + offsets[i], vec2i(0), bgDims - vec2i(1)), 0);
      if (n.a > 0.002) {
        let nD = decodeBgAlpha(n.a);
        if (abs(nD - curD) < 0.065) {
          let w = dirWeights[i];
          rgbSum += n.rgb * w;
          dSum += nD * w;
          wSum += w;
        }
      }
    }
    return vec4f(rgbSum / wSum, encodeBgAlpha(dSum / wSum));
  }

  // Fill pass: never overwrite already valid clean background.
  if (cur.a > 0.002) {
    return cur;
  }

  var minDeeperD = 2.0;
  var minAnyD = 2.0;
  for (var i: i32 = 0; i < 8; i++) {
    let n = textureLoad(texA, clamp(coord + offsets[i], vec2i(0), bgDims - vec2i(1)), 0);
    if (n.a > 0.002) {
      let nD = decodeBgAlpha(n.a);
      if (nD < dOrig - 0.035) {
        minDeeperD = min(minDeeperD, nD);
      }
      if (nD <= dOrig + 0.04) {
        minAnyD = min(minAnyD, nD);
      }
    }
  }

  let useDeeper = minDeeperD <= 1.5;
  let targetMin = select(minAnyD, minDeeperD, useDeeper);
  if (targetMin > 1.5) {
    return cur;
  }

  var rgbSum = vec3f(0.0);
  var dSum = 0.0;
  var wSum = 0.0;
  for (var i: i32 = 0; i < 8; i++) {
    let n = textureLoad(texA, clamp(coord + offsets[i], vec2i(0), bgDims - vec2i(1)), 0);
    if (n.a > 0.002) {
      let nD = decodeBgAlpha(n.a);
      let ok = select(nD <= dOrig + 0.04, nD < dOrig - 0.035, useDeeper);
      if (ok) {
        let w = dirWeights[i] * exp(-max(0.0, nD - targetMin) * 14.0);
        rgbSum += n.rgb * w;
        dSum += nD * w;
        wSum += w;
      }
    }
  }
  if (wSum <= 0.0) {
    return cur;
  }
  return vec4f(rgbSum / wSum, encodeBgAlpha(dSum / wSum));
}
`;

export const WGSL = [
  WGSL_UNIFORMS_AND_COMMON,
  WGSL_DEPTH_AND_GEOMETRY,
  WGSL_PARTICLES_AND_OPTICS,
  WGSL_LAYER_RENDERER,
  WGSL_ENTRY_POINTS,
].join("\n");
