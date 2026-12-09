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
  // x: ptrParallaxX (-1..1), y: ptrParallaxY (-1..1), z: ptrDepthZ (m), w: hasSceneSeg (0/1)
  pointerExtra: vec4f,
  // x: lightR, y: lightG, z: lightB, w: hasCustomColor (0/1)
  lightColorParams: vec4f,
  // x: lightLevel (0=balanced,1=subtle,2=dramatic,3=bright), y: lightMotion (0..11), z: shotProgress (<0 periodic), w: hasLightStyle (0/1)
  lightStyleParams: vec4f,
  // x: camOrbitX (-1..1), y: camOrbitY (-1..1), z: backCamOrbitX (-1..1), w: backCamOrbitY (-1..1)
  camera3dParams: vec4f,
  // x: hdrPipeline, y: multiBloom, z: crispDetail, w: hdrPassOut (0/1)
  qualityParams: vec4f,
};

struct SurfaceInfo {
  zOcc: f32,
  zRaw: f32,
  sky: f32,
  solidCov: f32,
  charCov: f32,
  openCov: f32,
  topEdge: f32,
  sheltered: f32,
};

struct DepthStrata {
  z0: f32,
  z1: f32,
  z2: f32,
  z3: f32,
  persp: f32,
  zTest: f32,
  zFloor: f32,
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

struct BaseOut {
  @location(0) color: vec4f,
  @location(1) pxData: vec4f,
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
@group(0) @binding(9) var backNormalAoTex: texture_2d<f32>;
@group(0) @binding(10) var frontNormalAoTex: texture_2d<f32>;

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
  var p3 = fract(vec3f(p.xyx) * vec3f(0.1031, 0.1030, 0.0973));
  p3 += dot(p3, p3.yzx + 33.33);
  return fract((p3.xx + p3.yz) * p3.zy);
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

fn fbm2(p_in: vec2f) -> f32 {
  let rot = mat2x2f(0.8, 0.6, -0.6, 0.8);
  let p1 = rot * p_in * 2.02 + vec2f(17.1, 31.7);
  return (0.5 * noise2(p_in) + 0.25 * noise2(p1)) * 1.25;
}

fn packParallaxData(px: ParallaxSample, screenUv: vec2f) -> vec4f {
  return vec4f(px.tuv.x - screenUv.x, px.tuv.y - screenUv.y, px.zScene, select(-1.0, px.skyScene, px.inside > 0.5));
}

fn unpackParallaxData(packed: vec4f, screenUv: vec2f, dp: DepthParams) -> ParallaxSample {
  let inside = select(0.0, 1.0, packed.w >= -0.5);
  let tuv = clamp(screenUv + packed.xy, vec2f(0.0), vec2f(1.0));
  let zScene = select(dp.subjectZ, packed.z, packed.z > 0.01);
  return ParallaxSample(tuv, inside, zScene, max(0.0, packed.w), true);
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

// Premultiplied-safe triangular-PDF dither (+-1 LSB) applied only to canvas-bound outputs.
fn ditherOut(c: vec4f, pixelPos: vec2f) -> vec4f {
  if (c.a <= 0.0) { return c; }
  let f = floor(max(0.0, u.timeParams.z) * 24.0);
  let o = vec2f(fract(f * 0.61803) * 97.0, fract(f * 0.38197) * 61.0);
  let n = hash21(pixelPos + o) + hash21(pixelPos.yx + o.yx + vec2f(31.7, 11.3)) - 1.0;
  let dMask = step(vec3f(1e-4), c.rgb);
  let rgb = clamp(c.rgb + dMask * (n * (1.0 / 255.0) * c.a), vec3f(0.0), vec3f(c.a));
  return vec4f(rgb, c.a);
}

fn selectLevel(lvl: i32, balanced: f32, subtle: f32, dramatic: f32, bright: f32) -> f32 {
  return select(select(balanced, subtle, lvl == 1), select(dramatic, bright, lvl == 3), lvl >= 2);
}

fn softClipKnee(rgb: vec3f, knee: f32) -> vec3f {
  return min(rgb, vec3f(knee)) + (vec3f(1.0) - vec3f(knee)) * tanh(max(vec3f(0.0), rgb - vec3f(knee)) / (1.0 - knee));
}

// Neutral piecewise filmic shoulder: exact identity up to 0.78 linear, smooth roll-off above.
fn tonemapHdr(c_in: vec3f) -> vec3f {
  let c = max(c_in, vec3f(0.0));
  let peak = max(c.r, max(c.g, c.b));
  let shoulder = 0.78;
  if (peak <= shoulder) { return c; }
  let over = peak - shoulder;
  let newPeak = shoulder + (1.0 - shoulder) * (over / (over + (1.0 - shoulder)));
  let mapped = c * (newPeak / max(peak, 1e-5));
  let desat = smoothstep(shoulder, 2.2, peak) * 0.35;
  return mix(mapped, vec3f(newPeak), desat);
}

fn srgbToLinear(c: vec3f) -> vec3f {
  let lo = c / 12.92;
  let hi = pow(max((c + vec3f(0.055)) / 1.055, vec3f(0.0)), vec3f(2.4));
  return select(hi, lo, c <= vec3f(0.04045));
}

fn linearToSrgb(c: vec3f) -> vec3f {
  let cl = max(c, vec3f(0.0));
  let lo = cl * 12.92;
  let hi = 1.055 * pow(cl, vec3f(1.0 / 2.4)) - vec3f(0.055);
  return clamp(select(hi, lo, cl <= vec3f(0.0031308)), vec3f(0.0), vec3f(1.0));
}

fn loadExactTexel(tex: texture_2d<f32>, pixelPos: vec2f) -> vec4f {
  let dims = vec2i(textureDimensions(tex));
  let coord = clamp(vec2i(pixelPos), vec2i(0), dims - vec2i(1));
  return textureLoad(tex, coord, 0);
}

fn cellBounds(fPos: vec2f, pad: vec2f) -> vec4i {
  return vec4i(
    select(0, -1, fPos.x < pad.x),
    select(0, 1, fPos.x > 1.0 - pad.x),
    select(0, -1, fPos.y < pad.y),
    select(0, 1, fPos.y > 1.0 - pad.y)
  );
}

fn sampleRgbWithCa(tex: texture_2d<f32>, uv: vec2f, radial: vec2f, caAmt: f32) -> vec3f {
  var rgb = textureSampleLevel(tex, texSampler, uv, 0.0).rgb;
  if (caAmt > 0.0001) {
    rgb.r = textureSampleLevel(tex, texSampler, mirrorClampUv(uv + radial), 0.0).r;
    rgb.b = textureSampleLevel(tex, texSampler, mirrorClampUv(uv - radial), 0.0).b;
  }
  return rgb;
}

// 5-tap CAS-style contrast-adaptive sharpening to recover artwork sharpness after parallax/zoom sampling.
fn sampleCrispStill(tex: texture_2d<f32>, uv: vec2f, texSize: vec2f, c: vec3f) -> vec3f {
  let inv = vec2f(1.0) / max(vec2f(64.0), texSize);
  let n = textureSampleLevel(tex, texSampler, mirrorClampUv(uv + vec2f(0.0, -inv.y)), 0.0).rgb;
  let s = textureSampleLevel(tex, texSampler, mirrorClampUv(uv + vec2f(0.0,  inv.y)), 0.0).rgb;
  let w = textureSampleLevel(tex, texSampler, mirrorClampUv(uv + vec2f(-inv.x, 0.0)), 0.0).rgb;
  let e = textureSampleLevel(tex, texSampler, mirrorClampUv(uv + vec2f( inv.x, 0.0)), 0.0).rgb;
  let minC = min(c, min(min(n, s), min(w, e)));
  let maxC = max(c, max(max(n, s), max(w, e)));
  let amp = clamp(min(minC, vec3f(1.0) - maxC) / max(maxC, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
  let k = -0.16 * sqrt(amp);
  return clamp((c + (n + s + w + e) * k) / (vec3f(1.0) + 4.0 * k), vec3f(0.0), vec3f(1.0));
}

fn unpackParallaxAt(pxTex: texture_2d<f32>, pixelPos: vec2f, uv: vec2f, dp: DepthParams) -> ParallaxSample {
  let pxDims = vec2i(textureDimensions(pxTex));
  let pxCoord = clamp(vec2i(pixelPos), vec2i(0), pxDims - vec2i(1));
  return unpackParallaxData(textureLoad(pxTex, pxCoord, 0), uv, dp);
}

const VOGEL8 = array<vec2f, 8>(
  vec2f( 0.250,  0.000), vec2f(-0.320,  0.295), vec2f( 0.048, -0.555), vec2f( 0.420,  0.520),
  vec2f(-0.745, -0.125), vec2f( 0.675, -0.470), vec2f(-0.215,  0.860), vec2f(-0.510, -0.785)
);

const BLOOM_TAPS4 = array<vec2f, 4>(
  vec2f( 0.380,  0.460), vec2f(-0.618, -0.145), vec2f( 0.564, -0.420), vec2f(-0.340,  0.660)
);
`;

const WGSL_DEPTH_AND_GEOMETRY = /* wgsl */ `
// Exact 1-FMA tap decoder for 16-bit packed RG8 inverse depth + B sky mask (65535 == 255 * 257).
const RG8_DECODE = vec2f(256.0 / 257.0, 1.0 / 257.0);

// Direct normalized inverse depth in [0, 1] (0 = far/sky, 1 = nearest) in 1 FMA with zero divisions.
fn decodeNormInvDepthFast(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i) -> f32 {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  return dot(textureLoad(depthTex, c, 0).rg, RG8_DECODE);
}

// Fast single-tap depth lookup with precomputed texture dimensions -> (zMeters, skyMask).
fn decodeDepthFastDims(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i, dp: DepthParams) -> vec2f {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  let px = textureLoad(depthTex, c, 0);
  let invZ = dp.invMin + dot(px.rg, RG8_DECODE) * max(1e-4, dp.invMax - dp.invMin);
  let z = clamp(1.0 / max(invZ, 1e-4), 0.1, 150.0);
  return vec2f(z, px.b);
}

// Fast single-tap (zMeters, invZ) lookup for optical DoF taps (1 division instead of 2).
fn decodeDepthZInvDims(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i, dp: DepthParams) -> vec2f {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  let px = textureLoad(depthTex, c, 0);
  let invZ = max(1e-4, dp.invMin + dot(px.rg, RG8_DECODE) * max(1e-4, dp.invMax - dp.invMin));
  return vec2f(clamp(1.0 / invZ, 0.1, 150.0), invZ);
}

fn decodeDepthFast(depthTex: texture_2d<f32>, uv: vec2f, dp: DepthParams) -> vec2f {
  return decodeDepthFastDims(depthTex, uv, vec2i(textureDimensions(depthTex)), dp);
}

fn decodeSceneSegDepth(seg: vec4f, dp: DepthParams) -> f32 {
  let uSeg = clamp(seg.r / max(seg.a, 1e-4), 0.0, 1.0);
  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  return clamp(1.0 / max(dp.invMin + uSeg * invSpan, 1e-4), 0.1, 150.0);
}

fn snapDepthWithSceneSeg(zOcc: f32, uv: vec2f, dp: DepthParams, minSolid: f32) -> f32 {
  let seg = textureSampleLevel(maskTex, texSampler, uv, 0.0);
  if (seg.b <= minSolid) {
    return zOcc;
  }
  let zSeg = decodeSceneSegDepth(seg, dp);
  return mix(zOcc, min(zOcc, zSeg * 1.04), smoothstep(0.12, 0.62, seg.b));
}

fn unprojectPos(uv: vec2f, z: f32, texSize: vec2f, fPxNorm: f32) -> vec3f {
  let maxDim = max(texSize.x, texSize.y);
  let fPx = max(16.0, fPxNorm * maxDim);
  let xy = (uv - vec2f(0.5)) * texSize * (z / fPx);
  return vec3f(xy, z);
}

fn projectPosToUv(pos: vec3f, texSize: vec2f, fPxNorm: f32) -> vec2f {
  let maxDim = max(texSize.x, texSize.y);
  let fPx = max(16.0, fPxNorm * maxDim);
  let z = max(0.05, pos.z);
  return (pos.xy * (fPx / z)) / max(vec2f(1.0), texSize) + vec2f(0.5);
}

// Hardware-bilinear sample of the one-time precomputed view-space normal (xyz) + 8-tap curvature AO (w).
fn sampleNormalAo(normalAoTex: texture_2d<f32>, uv: vec2f) -> vec4f {
  let s = textureSampleLevel(normalAoTex, texSampler, uv, 0.0);
  let rawN = vec3f(s.x * 2.0 - 1.0, s.y * 2.0 - 1.0, -max(0.001, s.z));
  let nLen = length(rawN);
  let n = select(vec3f(0.0, 0.0, -1.0), rawN / nLen, nLen > 1e-5);
  return vec4f(n, clamp(s.a, 0.72, 1.0));
}

// 9-step IGN-jittered 3D world-space ray-marched cast shadow with normal-offset origin, surface-crossing detection,
// hoisted projection math, early back-face/full-occlusion exit, SAM 3.1 solid-segment depth snapping, and soft penumbra.
fn sampleSoftShadow(
  depthTex: texture_2d<f32>,
  pos: vec3f,
  normal: vec3f,
  toLight: vec3f,
  texSize: vec2f,
  dp: DepthParams,
  ign: f32,
  hasSceneSeg: bool,
  isPointLight: bool
) -> f32 {
  let rayLen3D = length(toLight);
  if (rayLen3D < 0.08) {
    return 1.0;
  }
  // Early exit for surfaces turned cleanly away from the light (already shaded by attached self-shadowing).
  if (dot(normal, toLight / rayLen3D) < -0.18) {
    return 0.0;
  }
  let dDims = vec2i(textureDimensions(depthTex));
  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  let fPx = max(16.0, dp.fPxNorm * max(texSize.x, texSize.y));
  let projScale = vec2f(fPx) / max(vec2f(1.0), texSize);
  // Start slightly off the surface along the local normal to prevent flat-wall / sloped-floor self-shadow acne.
  let startP = pos + normal * max(0.024, pos.z * 0.022);
  let marchVec = select(toLight, (pos + toLight) - startP, isPointLight);
  var maxOcc = 0.0;
  var accOcc = 0.0;
  var weightSum = 0.0;
  var prevBehind = 0.0;
  var prevTapZ = -1.0;

  for (var s: i32 = 1; s <= 9; s++) {
    // Non-linear step distribution: denser near receiver for crisp contact shadows, wider near light for soft penumbra.
    let uRaw = (f32(s) - 0.35 + ign * 0.65) * (1.0 / 9.4);
    let frac = uRaw * (0.40 + 0.60 * uRaw);
    let sampleP = startP + marchVec * frac;
    let zRay = sampleP.z;
    if (zRay < 0.05) {
      if (marchVec.z <= 0.0) { break; }
      prevTapZ = -1.0;
      continue;
    }
    let sUv = sampleP.xy * (projScale / zRay) + vec2f(0.5);
    if (sUv.x < 0.0 || sUv.x > 1.0 || sUv.y < 0.0 || sUv.y > 1.0) {
      // A straight 3D ray projects to a straight 2D segment; once it exits the frame it cannot re-enter.
      break;
    }

    var zTap = decodeDepthFastDims(depthTex, sUv, dDims, dp).x;
    var segBoost = 0.0;
    if (hasSceneSeg) {
      let seg = textureSampleLevel(maskTex, texSampler, sUv, 0.0);
      let solid = clamp(seg.b, 0.0, 1.0);
      if (solid > 0.12) {
        let zSeg = decodeSceneSegDepth(seg, dp);
        let segW = smoothstep(0.12, 0.62, solid);
        zTap = mix(zTap, min(zTap, zSeg), segW);
        segBoost = segW;
      }
    }

    let behind = zRay - zTap;
    let bias = max(0.045, zTap * mix(0.042, 0.024, segBoost));
    let penumbra = max(0.15, zTap * (0.07 + 0.32 * frac));
    let maxThick = max(4.2, pos.z * 1.40 + segBoost * 18.0);
    let thickFade = 1.0 - smoothstep(maxThick * 0.72, maxThick * 1.15, behind);
    let emitterFade = select(1.0, 1.0 - smoothstep(0.86, 0.99, frac), isPointLight);

    // Surface-crossing detection: crossing from in front of a continuous surface to behind it catches thin/far occluders cleanly.
    let continuousSurf = prevTapZ > 0.0 && abs(zTap - prevTapZ) < max(0.45, zTap * 0.32);
    let crossed = continuousSurf && prevBehind <= bias && behind > bias;
    var blocked = smoothstep(bias, bias + penumbra, behind) * thickFade * emitterFade;
    if (crossed) {
      let crossBoost = mix(0.42, 0.94, segBoost) * smoothstep(bias, bias + penumbra * 0.65, behind);
      blocked = max(blocked, emitterFade * crossBoost);
    }
    let farDepthDamp = select(
      1.0 - smoothstep(max(7.5, dp.zP50 * 1.10), max(15.0, dp.zP90 * 0.90), pos.z) * (1.0 - segBoost),
      1.0,
      isPointLight
    );
    blocked *= farDepthDamp;
    let contactW = mix(1.0, 0.68, frac);
    maxOcc = max(maxOcc, blocked * contactW);
    accOcc += blocked * contactW;
    weightSum += contactW;
    prevBehind = behind;
    prevTapZ = zTap;
    if (maxOcc > 0.90 && s >= 4) {
      break;
    }
  }

  let meanOcc = accOcc / max(0.001, weightSum);
  let combinedOcc = clamp(maxOcc * 0.78 + meanOcc * 0.42, 0.0, 0.93);
  return 1.0 - combinedOcc;
}

// Map viewport UV into camera-transformed world UV (with subject-pivoted dolly framing, rotation, and 3D viewpoint overscan).
fn cameraUv(uv: vec2f, cam: vec4f, angleRad: f32, aspect: f32, dp: DepthParams, camOrbit: vec2f) -> vec2f {
  let ds = select(0.0, dp.depthStrength * dp.parallaxScale, dp.hasDepth > 0.5);
  let totalOrbit = u.pointerExtra.xy + camOrbit;
  let orbitMag = clamp(length(totalOrbit), 0.0, 1.35);
  let orbitZoom = 1.0 + 0.012 * orbitMag * ds;
  let s = max(0.5, cam.z * orbitZoom);
  let dollyFactor = clamp((cam.z - 1.0) * 12.5 + orbitMag * 0.45, 0.0, 1.0);
  let pivot = mix(vec2f(0.5), clamp(dp.subjectUv, vec2f(0.28, 0.34), vec2f(0.72, 0.62)), 0.26 * ds * dollyFactor);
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

// Adaptive front-to-back heightfield ray-march + 4-step binary & secant polish for crisp, rigid 2.5D parallax
// paired with fast-path flat-interior disocclusion detection and perspective-correct clean-background plane projection.
fn parallaxContainUv(
  camUv: vec2f,
  res: vec2f,
  texSize: vec2f,
  depthTex: texture_2d<f32>,
  bgTex: texture_2d<f32>,
  dp: DepthParams,
  cam: vec4f,
  camOrbit: vec2f
) -> ParallaxHit {
  let rawBase = containUvRaw(camUv, res, texSize);
  let insideOverscan = select(0.0, 1.0, rawBase.x >= -0.065 && rawBase.x <= 1.065 && rawBase.y >= -0.065 && rawBase.y <= 1.065);
  let baseUv = mirrorClampUv(rawBase.xy);
  let strength = dp.depthStrength * dp.parallaxScale;
  if (dp.hasDepth <= 0.5 || strength <= 0.01 || insideOverscan <= 0.5) {
    return ParallaxHit(baseUv, baseUv, rawBase.z, 0.0, 0.0);
  }
  let orbitPan = (u.pointerExtra.xy + camOrbit) * 0.0175;
  let panVec = -cam.xy * 0.56 + orbitPan;
  let dolly = cam.z - 1.0;
  let radial = (baseUv - dp.subjectUv) * (dolly * 0.34);
  var viewShift = (panVec - radial) * strength;
  let shiftLen = length(viewShift);
  if (shiftLen <= 0.0003) {
    return ParallaxHit(baseUv, baseUv, rawBase.z, 0.0, 0.0);
  }
  let maxShift = 0.0215 * strength;
  if (shiftLen > maxShift) {
    viewShift = viewShift * (maxShift / shiftLen);
  }
  let clampedLen = length(viewShift);
  let rayDir = viewShift / max(1e-6, clampedLen);
  let texel = vec2f(1.0) / max(vec2f(64.0), texSize);
  let texelStep = length(rayDir * texel);
  let shiftPx = clampedLen / max(1e-6, texelStep);

  let dDims = vec2i(textureDimensions(depthTex));
  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  // Couple the 3D parallax pivot plane to the active optical focus depth so focus switching shifts both sharpness and 3D pivot.
  let pivotZ = select(dp.subjectZ, dp.focusZ, dp.focusZ > 0.0);
  let dPivot = clamp((1.0 / max(pivotZ, 0.25) - dp.invMin) / invSpan, 0.08, 0.92);

  // Adaptive linear step count scaled to actual pixel displacement (7..16 steps + 4-step binary & secant polish).
  let nSteps = clamp(i32(ceil(shiftPx * 1.05)), 7, 16);
  let invSteps = 1.0 / f32(nSteps);
  var prevD = 1.0;
  var prevUv = mirrorClampUv(baseUv + viewShift * (1.0 - dPivot));
  var prevSurfD = decodeNormInvDepthFast(depthTex, prevUv, dDims);
  var hit = prevSurfD >= prevD;
  var hiD = prevD;
  var loD = 0.0;
  var hiSurfD = prevSurfD;
  var loSurfD = prevSurfD;

  if (!hit) {
    for (var s: i32 = 1; s <= 16; s++) {
      if (s > nSteps) { break; }
      let curD = 1.0 - f32(s) * invSteps;
      let curUv = mirrorClampUv(baseUv + viewShift * (curD - dPivot));
      let curSurfD = decodeNormInvDepthFast(depthTex, curUv, dDims);
      if (curSurfD >= curD) {
        hit = true;
        hiD = prevD;
        loD = curD;
        hiSurfD = prevSurfD;
        loSurfD = curSurfD;
        break;
      }
      prevD = curD;
      prevUv = curUv;
      prevSurfD = curSurfD;
    }
  }

  var finalD = 0.0;
  if (hit) {
    var aD = hiD;
    var bD = loD;
    var aErr = hiSurfD - hiD;
    var bErr = loSurfD - loD;
    for (var r: i32 = 0; r < 4; r++) {
      let midD = 0.5 * (aD + bD);
      let midUv = mirrorClampUv(baseUv + viewShift * (midD - dPivot));
      let midErr = decodeNormInvDepthFast(depthTex, midUv, dDims) - midD;
      if (midErr >= 0.0) {
        bD = midD;
        bErr = midErr;
      } else {
        aD = midD;
        aErr = midErr;
      }
    }
    // Linear secant polish across the narrow final bracket removes 1-texel staircase shimmer on slow pans.
    let denom = bErr - aErr;
    let frac = select(0.5, clamp(-aErr / denom, 0.0, 1.0), abs(denom) > 1e-4);
    finalD = mix(aD, bD, frac);
  }
  let pUv = mirrorClampUv(baseUv + viewShift * (finalD - dPivot));

  // Merged directional edge probes with fast-path exit on smooth interior surfaces (4 taps instead of 9).
  let p1 = rayDir * max(texelStep * 1.5, clampedLen * 0.08);
  let n1 = rayDir * max(texelStep * 2.1, clampedLen * 0.08);
  let n2 = rayDir * max(texelStep * 4.4, clampedLen * 0.22);
  let dHit = decodeNormInvDepthFast(depthTex, pUv, dDims);
  let dPos1 = decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv + p1), dDims);
  let dNeg1 = decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - n1), dDims);
  let dNeg2 = decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - n2), dDims);
  let dAheadNear = max(dNeg1, dNeg2);
  let dAfter = max(dHit, dAheadNear);

  // Flat interior fast-path: if local neighborhood has no depth discontinuity near the ray, skip far cliff/halo probes.
  if (dAfter - min(dHit, dPos1) < 0.032 && dAheadNear - finalD < 0.045) {
    return ParallaxHit(pUv, pUv, rawBase.z, 0.0, dHit);
  }

  let p2 = rayDir * max(texelStep * 3.5, clampedLen * 0.22);
  let p3 = rayDir * max(texelStep * 5.5, clampedLen * 0.34);
  let n3 = rayDir * (texelStep * 6.5);
  let dBeforeNear = min(dPos1, decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv + p2), dDims));
  let dBefore = min(dBeforeNear, decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv + p3), dDims));
  let dAhead = max(dAheadNear, decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - n3), dDims));

  let cliff = dAfter - dBefore;
  let gapOpenPx = (clampedLen * max(0.0, cliff)) / max(1e-6, texelStep);
  let motionActive = smoothstep(0.45, 1.8, gapOpenPx);

  // 1) Direct cliff / stretched side-wall hit & immediate retreating-edge transition.
  let cliffW = smoothstep(0.055, 0.115, cliff);
  let belowFg = smoothstep(0.004, 0.026, dAfter - finalD);
  let wallDisocc = cliffW * belowFg * motionActive;

  // 2) Retreating-silhouette halo feather (3-6px outside a disoccluding edge).
  let aheadJump = dAhead - finalD;
  let aheadGapPx = (clampedLen * max(0.0, aheadJump)) / max(1e-6, texelStep);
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
  cam: vec4f,
  camOrbit: vec2f
) -> ParallaxSample {
  let hit = parallaxContainUv(worldUv, res, texSize, depthTex, bgTex, dp, cam, camOrbit);
  let effUv = mix(hit.tuv, hit.bgUv, step(0.5, hit.disocc));
  var zScene = dp.subjectZ;
  var skyScene = 0.0;
  if (hit.inside > 0.5 && dp.hasDepth > 0.5 && dp.depthStrength > 0.01) {
    let tap = decodeDepthFast(depthTex, hit.tuv, dp);
    zScene = tap.x;
    skyScene = tap.y;
    if (hit.disocc > 0.001) {
      let invSpan = max(1e-4, dp.invMax - dp.invMin);
      let zBg = clamp(1.0 / max(dp.invMin + hit.dBg * invSpan, 1e-4), 0.1, 150.0);
      zScene = mix(zScene, zBg, hit.disocc);
    }
  }
  return ParallaxSample(effUv, hit.inside, zScene, skyScene, true);
}

// Project a particle/fog plane at metric depth planeZ with true 3D camera + pointer parallax.
fn planeParallaxUv(worldUv: vec2f, cam: vec4f, planeZ: f32, dp: DepthParams, camOrbit: vec2f) -> vec2f {
  let ptrShift = u.pointerExtra.xy + camOrbit;
  if (dp.hasDepth <= 0.5 || dp.depthStrength <= 0.01) {
    return worldUv + ptrShift * 0.014;
  }
  let invSpan = max(0.08, dp.invMax - dp.invMin);
  let pivotZ = select(dp.subjectZ, dp.focusZ, dp.focusZ > 0.0);
  let invPivot = 1.0 / max(pivotZ, 0.25);
  let invP = 1.0 / max(planeZ, 0.25);
  let relInv = clamp((invP - invPivot) / invSpan, -0.75, 1.35);
  let panVec = -cam.xy + ptrShift * 0.036;
  let dolly = cam.z - 1.0;
  let radial = (worldUv - dp.subjectUv) * (dolly * 0.48 * relInv);
  let shift = (panVec * 0.85 * relInv - radial) * dp.depthStrength * dp.parallaxScale;
  return worldUv + clamp(shift, vec2f(-0.16), vec2f(0.16));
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

// Fuse Depth Pro 2 metric depth with crisp SAM scene segments (when bound in maskTex) and detect upward silhouette ledges.
fn resolveSurfaceInfo(
  depthTex: texture_2d<f32>,
  dTuv: vec2f,
  zScene: f32,
  skyScene: f32,
  dp: DepthParams,
  useD: bool,
  maskMode: f32,
  hasMask: bool,
  hasSceneSeg: bool,
  needContours: bool
) -> SurfaceInfo {
  var zOcc = zScene;
  var sky = skyScene;
  var solidCov = 0.0;
  var charCov = 0.0;
  var openCov = 0.0;
  var topEdge = 0.0;
  var sheltered = 0.0;

  if (hasSceneSeg) {
    let seg = textureSampleLevel(maskTex, texSampler, dTuv, 0.0);
    solidCov = clamp(seg.b, 0.0, 1.0);
    charCov = clamp(min(seg.g, seg.b), 0.0, 1.0);
    openCov = clamp(max(0.0, seg.g - seg.b), 0.0, 1.0);
    if (solidCov > 0.04) {
      let segSnap = smoothstep(0.12, 0.62, solidCov);
      if (useD) {
        let zSeg = decodeSceneSegDepth(seg, dp);
        // Inside crisp SAM silhouettes, snap depth-map edge bleed cleanly to the segment's metric plane.
        zOcc = mix(zOcc, min(zOcc, zSeg * 1.04), segSnap);
      }
      sky *= (1.0 - segSnap);
    }
    if (needContours) {
      let segAbove1 = textureSampleLevel(maskTex, texSampler, clamp(dTuv - vec2f(0.0, 0.011), vec2f(0.0), vec2f(1.0)), 0.0);
      let segAbove2 = textureSampleLevel(maskTex, texSampler, clamp(dTuv - vec2f(0.0, 0.024), vec2f(0.0), vec2f(1.0)), 0.0);
      let segBelow = textureSampleLevel(maskTex, texSampler, clamp(dTuv + vec2f(0.0, 0.014), vec2f(0.0), vec2f(1.0)), 0.0);
      let samTop = smoothstep(0.20, 0.72, solidCov) * (1.0 - smoothstep(0.14, 0.52, max(segAbove1.b, segAbove2.b * 0.75)));
      let samBounce = smoothstep(0.24, 0.74, segBelow.b) * (1.0 - smoothstep(0.14, 0.52, solidCov));
      topEdge = max(samTop, samBounce * 0.85);
    }
  } else if (needContours && hasMask && maskMode >= 1.5) {
    let mHere = textureSampleLevel(maskTex, texSampler, dTuv, 0.0).a;
    let mBelow = textureSampleLevel(maskTex, texSampler, clamp(dTuv + vec2f(0.0, 0.014), vec2f(0.0), vec2f(1.0)), 0.0).a;
    topEdge = max(topEdge, smoothstep(0.22, 0.72, mBelow) * (1.0 - smoothstep(0.14, 0.52, mHere)) * 0.85);
  }

  if (needContours && useD) {
    let dDims = vec2i(textureDimensions(depthTex));
    let zUp1 = decodeDepthFastDims(depthTex, clamp(dTuv - vec2f(0.0, 0.012), vec2f(0.0), vec2f(1.0)), dDims, dp).x;
    let zUp2 = decodeDepthFastDims(depthTex, clamp(dTuv - vec2f(0.0, 0.026), vec2f(0.0), vec2f(1.0)), dDims, dp).x;
    let cliff = smoothstep(1.25, 1.85, max(zUp1, zUp2) / max(0.25, zOcc)) * (1.0 - smoothstep(0.30, 0.75, sky));
    topEdge = max(topEdge, cliff * (1.0 - openCov));
    let zOver = decodeDepthFastDims(depthTex, clamp(dTuv - vec2f(0.0, 0.085), vec2f(0.0), vec2f(1.0)), dDims, dp).x;
    sheltered = smoothstep(0.62, 0.32, zOver / max(0.25, zOcc)) * 0.65;
  }

  return SurfaceInfo(zOcc, zScene, sky, solidCov, charCov, openCov, topEdge, sheltered);
}

// Compute mode-aware 4-plane depth strata and perspective scale for full_frame, inside, outside, and behind layers.
fn computeDepthStrata(dp: DepthParams, maskMode: f32, maskRefZ: f32, zOcc: f32, useD: bool) -> DepthStrata {
  var z0 = max(0.25, dp.zP10 * 0.74);
  var z1 = max(z0 + 0.30, mix(dp.zP10, dp.subjectZ, 0.65));
  var z2 = max(z1 + 0.45, max(dp.subjectZ * 1.12, dp.zP50 * 0.92));
  var z3 = max(z2 + 0.80, dp.zP90 * 0.90);
  var persp = 1.0;
  var zTest = zOcc;
  var zFloor = max(0.25, dp.subjectZ * 0.52);

  if (useD && maskRefZ > 0.05) {
    if (maskMode >= 2.5) {
      // Behind mode: start all atmospheric planes strictly behind the target segment's depth with realistic foreshortening.
      let floorZ = max(z0, maskRefZ * 1.04);
      let ceilZ = max(floorZ + 3.5, dp.zP90 * 0.96);
      z0 = floorZ;
      z1 = mix(floorZ, ceilZ, 0.28);
      z2 = mix(floorZ, ceilZ, 0.60);
      z3 = mix(floorZ, ceilZ, 0.92);
      persp = clamp(maskRefZ / max(1.2, dp.subjectZ * 0.85), 1.05, 2.5);
      zFloor = max(zFloor, maskRefZ * 1.02);
    } else if (maskMode > 0.5 && maskMode < 1.5) {
      // Inside mode (e.g. window/doorway/alcove): foreshorten scale to region depth and allow weather through flat glass panes
      // while still letting closer foreground objects (zOcc < maskRefZ * 0.86) occlude it cleanly.
      persp = clamp(maskRefZ / max(1.2, dp.subjectZ * 0.85), 0.78, 2.4);
      let baseZ = max(0.35, maskRefZ * 0.96);
      let spanZ = max(2.5, dp.zP90 - baseZ);
      z0 = baseZ;
      z1 = baseZ + spanZ * 0.25;
      z2 = baseZ + spanZ * 0.58;
      z3 = baseZ + spanZ * 0.92;
      zFloor = max(0.25, baseZ * 0.85);
      let onGlassPlane = zOcc >= maskRefZ * 0.86 && zOcc <= maskRefZ * 1.18;
      zTest = select(zOcc, max(zOcc, z3 * 1.25), onGlassPlane);
    }
  }

  return DepthStrata(z0, z1, z2, z3, persp, zTest, zFloor);
}
`;

const WGSL_PARTICLES_AND_OPTICS = /* wgsl */ `
fn particleVis(zScene: f32, planeZ: f32, dp: DepthParams) -> f32 {
  if (dp.hasDepth <= 0.5 || dp.depthStrength <= 0.01) {
    return 1.0;
  }
  let occ = smoothstep(planeZ * 0.88, planeZ * 1.04, zScene);
  return mix(1.0, occ, dp.depthStrength);
}

// True 3D world-space horizontal floor/ground puddle ripples + impact splash crowns projected onto (pos.x, pos.z).
// Two overlapping metric grids foreshorten and shrink naturally with perspective along floors, roads, and tables.
fn rainFloorSplashCell(p: vec2f, t: f32, seedOff: vec2f, speedScale: f32) -> f32 {
  let cell = floor(p);
  let rnd = hash22(cell + seedOff);
  if (rnd.x < 0.44) { return 0.0; }
  let rndPos = hash22(cell * 1.37 + seedOff + vec2f(19.7, 43.1));
  let jitter = (rndPos - vec2f(0.5)) * 0.50;
  let f = fract(p) - vec2f(0.5) - jitter;
  let cycle = fract(t * (1.8 + rnd.y * 1.5) * speedScale + rnd.x * 7.13);
  let radius = 0.04 + cycle * 0.24;
  let distW = length(f);
  let ring1 = exp(-pow((distW - radius) / 0.044, 2.0));
  let ring2 = exp(-pow((distW - radius * 0.54) / 0.036, 2.0)) * 0.50;
  let fade = smoothstep(0.0, 0.08, cycle) * (1.0 - smoothstep(0.42, 0.95, cycle));
  let crown = invSmooth(0.0, 0.11, distW) * smoothstep(0.0, 0.05, cycle) * (1.0 - smoothstep(0.14, 0.34, cycle)) * 0.84;
  return ((ring1 + ring2) * fade * 0.86 + crown) * (0.50 + 0.50 * rnd.y);
}

fn rainFloorSplash3D(worldXZ: vec2f, t: f32, zScene: f32, dp: DepthParams) -> f32 {
  let unitScale = clamp(3.2 / max(0.8, dp.subjectZ * 0.65), 0.75, 3.4);
  let rot2 = mat2x2f(0.7986, 0.6018, -0.6018, 0.7986);
  let p1 = worldXZ * unitScale;
  let p2 = (rot2 * worldXZ) * (unitScale * 1.85) + vec2f(17.3, 9.1);
  let coarse = rainFloorSplashCell(p1, t, vec2f(0.0, 0.0), 1.0);
  let fine = rainFloorSplashCell(p2, t, vec2f(31.7, 13.4), 1.28) * 0.72;
  // Anti-alias distant micro-ripples cleanly before world cells approach sub-pixel size.
  let maxSplashZ = min(13.0, max(5.5, dp.zP50 * 1.45));
  let distAA = 1.0 - smoothstep(maxSplashZ * 0.52, maxSplashZ, zScene);
  return clamp(coarse + fine, 0.0, 1.15) * distAA;
}

// Tangent-plane gravity-aligned 3D damp runnels with leading droplet bead on upright & sloped walls.
// Projects world gravity (0, +1, 0) into the local surface tangent basis (across, down) so receding side walls never stretch.
fn rainWallRunnels3D(pos3D: vec3f, normal: vec3f, t: f32, dp: DepthParams) -> f32 {
  let grav = vec3f(0.0, 1.0, 0.0);
  let gt = grav - normal * dot(grav, normal);
  let slope = length(gt);
  if (slope < 0.28) { return 0.0; }
  let dn = gt / slope;
  let axRaw = cross(dn, normal);
  let axLen = length(axRaw);
  let ax = select(vec3f(1.0, 0.0, 0.0), axRaw / max(1e-4, axLen), axLen > 1e-4);

  let unitScale = clamp(2.6 / max(0.9, dp.subjectZ * 0.65), 0.65, 2.8);
  let uAcross = dot(pos3D, ax) * unitScale * 2.1;
  let vDown = dot(pos3D, dn) * unitScale * 0.78;
  let col = floor(uAcross);
  let colRnd = hash21(vec2f(col, 19.3));
  let st = vec2f(uAcross, vDown - t * (0.44 + colRnd * 0.52) * slope);
  let id = floor(st);
  let f = fract(st);
  let rnd = hash22(id + vec2f(7.3, 3.1));
  if (rnd.x < 0.64) { return 0.0; }
  let cx = 0.22 + rnd.y * 0.56 + sin(st.y * 3.8 + rnd.x * 6.28) * 0.045;
  let dx = abs(f.x - cx);
  let beadY = 0.78;
  let trailW = mix(0.048, 0.088, smoothstep(0.56, beadY, f.y));
  let trail = invSmooth(0.0, trailW, dx) * smoothstep(0.14, 0.68, f.y) * invSmooth(beadY, 0.90, f.y);
  let headBead = invSmooth(0.0, 0.095, length(vec2f((f.x - cx) * 1.15, (f.y - beadY) * 1.8)));
  return clamp(trail * 0.85 + headBead * 0.70, 0.0, 1.0) * (0.45 + 0.55 * rnd.y) * smoothstep(0.28, 0.65, slope);
}

// Micro-bounce spray droplets triggered along top contours of SAM segments and depth silhouette cliffs.
fn rainEdgeSplash(uv: vec2f, aspect: f32, t: f32) -> f32 {
  let p = vec2f(uv.x * aspect * 42.0, uv.y * 28.0);
  let cell = floor(p);
  let f = fract(p) - vec2f(0.5);
  let rnd = hash22(cell + vec2f(11.3, 5.7));
  if (rnd.x < 0.44) { return 0.0; }
  let cycle = fract(t * (2.6 + rnd.y * 2.1) + rnd.x * 9.37);
  let arcX = (rnd.y - 0.5) * 0.42 * cycle;
  let arcY = 0.24 - 0.56 * cycle + 0.48 * cycle * cycle;
  let d = length(vec2f(f.x - arcX, f.y - arcY));
  let drop = invSmooth(0.0, 0.16, d) * smoothstep(0.0, 0.08, cycle) * (1.0 - smoothstep(0.45, 1.0, cycle));
  return drop * (0.55 + 0.45 * rnd.x);
}

// Subtle slow-running raindrop beads on glass panes when rain is masked inside a window segment.
fn rainGlassBeads(uv: vec2f, aspect: f32, t: f32) -> f32 {
  let grid = vec2f(22.0 * aspect, 9.5);
  let p = uv * grid;
  let col = floor(p.x);
  let colRnd = hash21(vec2f(col, 13.7));
  let trickle = t * (0.22 + colRnd * 0.28) + sin(t * 1.4 + colRnd * 6.28) * 0.08;
  let st = vec2f(p.x, p.y - trickle);
  let id = floor(st);
  let f = fract(st);
  let rnd = hash22(id + vec2f(4.1, 9.2));
  if (rnd.x < 0.62) { return 0.0; }
  let wobble = sin(st.y * 4.5 + rnd.y * 6.28) * 0.08;
  let cx = 0.22 + rnd.y * 0.56 + wobble;
  let cy = 0.25 + rnd.x * 0.45;
  let bead = invSmooth(0.0, 0.10, length(vec2f((f.x - cx) * 1.35, f.y - cy)));
  let trail = invSmooth(0.0, 0.042, abs(f.x - cx)) * smoothstep(cy - 0.32, cy, f.y) * step(f.y, cy) * 0.35;
  return clamp(bead + trail, 0.0, 1.0) * (0.45 + 0.55 * rnd.y);
}

// Per-drop depth-occluded, bokeh-softened slanting rain with teardrop leading-head luminance profile.
fn rainLayerDepth(
  uv: vec2f,
  t: f32,
  scale: vec2f,
  speed: f32,
  slantAmt: f32,
  densityThresh: f32,
  bokeh: f32,
  zMin: f32,
  zMax: f32,
  zTest: f32,
  dp: DepthParams,
  useD: bool
) -> f32 {
  if (useD && dp.depthStrength >= 0.99 && zTest < zMin * 0.86) {
    return 0.0;
  }
  let gust = slantAmt + sin(t * 0.42 + uv.y * 1.6) * 0.020;
  let slant = vec2f(uv.x + uv.y * gust, uv.y);
  let st = slant * scale + vec2f(0.0, -t * speed);
  let id = floor(st);
  let f = fract(st);
  let rnd = hash21(id);
  if (rnd < densityThresh) { return 0.0; }
  let x = fract(rnd * 17.31) * 0.66 + 0.17;
  let dx = abs(f.x - x);
  let halfW = 0.038 * mix(1.0, bokeh, 0.72);
  if (dx >= halfW) { return 0.0; }
  let yStart = fract(rnd * 31.73) * 0.24;
  if (f.y < yStart) { return 0.0; }
  let rnd2 = hash21(id + vec2f(37.17, 19.43));
  let len = 0.42 + fract(rnd2 * 13.7) * 0.28;
  if (f.y > yStart + len + 0.02) { return 0.0; }
  let dropZ = mix(zMin, zMax, rnd2);
  let vis = select(1.0, particleVis(zTest, dropZ, dp), useD);
  if (vis <= 0.005) { return 0.0; }
  let energyNorm = 1.0 / sqrt(max(1.0, bokeh));
  let crossProfile = invSmooth(0.0, halfW, dx);
  let uAlong = clamp((f.y - yStart) / max(0.05, len), 0.0, 1.0);
  let inSpan = smoothstep(yStart, yStart + 0.04, f.y) * invSmooth(yStart + len - 0.04, yStart + len + 0.02, f.y);
  let headProfile = 0.30 + 0.70 * pow(uAlong, 1.4);
  let streak = crossProfile * inSpan * headProfile * energyNorm;
  return streak * (0.48 + 0.52 * rnd) * vis;
}

// Per-particle depth-occluded soft dots with exact bounding-box cell culling, swirling turbulence, twinkle, and bokeh.
fn particleDotsDepth(
  uv: vec2f,
  aspect: f32,
  t: f32,
  grid: f32,
  speedX: f32,
  speedY: f32,
  sway: f32,
  radius: f32,
  soft: f32,
  densityThresh: f32,
  twinkleAmp: f32,
  bokeh: f32,
  zMin: f32,
  zMax: f32,
  zTest: f32,
  dp: DepthParams,
  useD: bool
) -> vec2f {
  if (useD && dp.depthStrength >= 0.99 && zTest < zMin * 0.86) {
    return vec2f(0.0);
  }
  let cur = vec2f(uv.x * aspect, uv.y) * grid + vec2f(-t * speedX, -t * speedY);
  let baseCell = floor(cur);
  let fCur = cur - baseCell;
  let energyNorm = 1.0 / sqrt(max(1.0, bokeh));
  let maxR = radius * soft;
  let maxR2 = maxR * maxR;
  let padX = maxR + 0.36 * sway - 0.5;
  let padY = maxR + 0.26 + 0.14 * sway - 0.5;
  let cb = cellBounds(fCur, vec2f(padX, padY));
  var acc = 0.0;
  var tint = 0.0;
  for (var dy: i32 = cb.z; dy <= cb.w; dy++) {
    for (var dx: i32 = cb.x; dx <= cb.y; dx++) {
      let cell = baseCell + vec2f(f32(dx), f32(dy));
      let rnd = hash22(cell);
      if (rnd.x > densityThresh) {
        let dropZ = mix(zMin, zMax, fract(rnd.x * 19.7 + rnd.y * 7.3));
        let vis = select(1.0, particleVis(zTest, dropZ, dp), useD);
        if (vis > 0.005) {
          let phase = rnd.y * 6.2831;
          let offset = vec2f(
            0.5 + (sin(t * (0.85 + rnd.x * 0.45) + phase) * 0.72 + cos(t * 0.42 + phase * 1.7) * 0.28) * sway * 0.36,
            0.5 + (rnd.x - 0.5) * 0.52 + cos(t * (0.62 + rnd.y * 0.35) + phase) * sway * 0.14
          );
          let rel = cur - (cell + offset);
          let d2 = dot(rel, rel);
          if (d2 < maxR2) {
            let d = sqrt(d2);
            let r = radius * (0.58 + 0.42 * rnd.y);
            let tw = 0.5 + 0.5 * sin(t * (2.6 + rnd.x * 3.4) + phase * 2.1);
            let twinkle = 1.0 - twinkleAmp + twinkleAmp * (tw * tw);
            let alpha = invSmooth(r * 0.18, r * soft, d) * (0.48 + 0.52 * rnd.y) * twinkle * energyNorm * vis;
            acc = max(acc, alpha);
            tint = max(tint, rnd.y * alpha);
          }
        }
      }
    }
  }
  return vec2f(acc, tint);
}

// Rising incandescent ember sparks with exact bounding-box cell culling, convective turbulence, velocity elongation, and depth occlusion.
fn emberLayerDepth(
  uv: vec2f,
  aspect: f32,
  t: f32,
  grid: f32,
  speedY: f32,
  swirl: f32,
  sizeScale: f32,
  bokeh: f32,
  zMin: f32,
  zMax: f32,
  zTest: f32,
  dp: DepthParams,
  useD: bool
) -> vec4f {
  if (useD && dp.depthStrength >= 0.99 && zTest < zMin * 0.86) {
    return vec4f(0.0);
  }
  let cur = vec2f(uv.x * aspect, uv.y) * grid + vec2f(sin(t * 0.25 + uv.y * 2.2) * 0.28, t * speedY);
  let baseCell = floor(cur);
  let fCur = cur - baseCell;
  let energyNorm = 1.0 / sqrt(max(1.0, bokeh));
  let bokehMix = mix(1.0, bokeh, 0.55);
  let maxReach = sizeScale * 1.1 * bokehMix * 3.0 * 2.38;
  let maxReach2 = maxReach * maxReach;
  let cb = cellBounds(fCur, vec2f(maxReach + swirl - 0.5, maxReach + 0.16 - 0.5));
  var out = vec4f(0.0);
  for (var dy: i32 = cb.z; dy <= cb.w; dy++) {
    for (var dx: i32 = cb.x; dx <= cb.y; dx++) {
      let cell = baseCell + vec2f(f32(dx), f32(dy));
      let rnd = hash22(cell);
      if (rnd.x > 0.44) {
        let dropZ = mix(zMin, zMax, fract(rnd.x * 23.1 + rnd.y * 11.7));
        let vis = select(1.0, particleVis(zTest, dropZ, dp), useD);
        if (vis > 0.005) {
          let phase = rnd.y * 6.2831;
          let freq = 1.25 + rnd.x * 1.15;
          let driftX = (sin(t * freq + phase) * 0.65 + cos(t * freq * 0.55 + phase * 1.7) * 0.35) * swirl;
          let driftY = cos(t * (0.9 + rnd.y * 0.7) + phase) * 0.16;
          let rel = cur - (cell + vec2f(0.5 + driftX, 0.5 + driftY));
          if (dot(rel, rel) < maxReach2) {
            // Align spark streak gently along instantaneous buoyant velocity.
            let vel = normalize(vec2f(cos(t * freq + phase) * freq * swirl * 0.5, -speedY));
            let along = dot(rel, vel);
            let across = dot(rel, vec2f(-vel.y, vel.x));
            let r = sizeScale * (0.65 + 0.45 * rnd.y) * bokehMix;
            let stretch = 1.85 + rnd.x * 1.15;
            let d = length(vec2f(across / max(0.02, r), along / max(0.03, r * stretch)));
            if (d < 2.35) {
              let life = 0.35 + 0.65 * pow(0.5 + 0.5 * sin(t * (3.2 + rnd.x * 4.8) + phase * 1.9), 1.6);
              let core = invSmooth(0.0, 0.85, d) * life * vis * energyNorm;
              let halo = invSmooth(0.0, 2.35, d) * life * 0.52 * vis * energyNorm;
              if (halo > 0.002) {
                let temp = clamp(core * 1.25 + rnd.y * 0.42, 0.0, 1.0);
                let hotCol = mix(vec3f(1.0, 0.24, 0.05), vec3f(1.0, 0.72, 0.24), smoothstep(0.0, 0.65, temp));
                let col = mix(hotCol, vec3f(1.0, 0.96, 0.78), smoothstep(0.65, 1.0, temp));
                out = blendScreen(out, col, clamp(core + halo, 0.0, 0.96));
              }
            }
          }
        }
      }
    }
  }
  return out;
}

// Translucent rim-lit rising underwater bubbles with exact bounding-box cell culling & per-bubble depth occlusion.
fn bubbleLayerDepth(
  uv: vec2f,
  aspect: f32,
  t: f32,
  grid: f32,
  speedY: f32,
  radius: f32,
  bokeh: f32,
  zMin: f32,
  zMax: f32,
  zTest: f32,
  dp: DepthParams,
  useD: bool
) -> f32 {
  if (useD && dp.depthStrength >= 0.99 && zTest < zMin * 0.86) {
    return 0.0;
  }
  let cur = vec2f(uv.x * aspect, uv.y) * grid + vec2f(0.0, t * speedY);
  let baseCell = floor(cur);
  let fCur = cur - baseCell;
  let bokehMix = mix(1.0, bokeh, 0.5);
  let maxR = radius * 1.06 * bokehMix * (1.2 + 0.45 * bokeh);
  let maxR2 = maxR * maxR;
  let cb = cellBounds(fCur, vec2f(maxR + 0.28 - 0.5, maxR + 0.23 - 0.5));
  var acc = 0.0;
  for (var dy: i32 = cb.z; dy <= cb.w; dy++) {
    for (var dx: i32 = cb.x; dx <= cb.y; dx++) {
      let cell = baseCell + vec2f(f32(dx), f32(dy));
      let rnd = hash22(cell);
      if (rnd.x > 0.44) {
        let dropZ = mix(zMin, zMax, fract(rnd.x * 17.9 + rnd.y * 5.3));
        let vis = select(1.0, particleVis(zTest, dropZ, dp), useD);
        if (vis > 0.005) {
          let phase = rnd.y * 6.2831;
          let wobble = sin(t * (1.6 + rnd.x * 1.2) + phase) * 0.28;
          let rel = cur - (cell + vec2f(0.5 + wobble, 0.5 + (rnd.x - 0.5) * 0.46));
          let d2 = dot(rel, rel);
          if (d2 < maxR2) {
            let r = radius * (0.58 + 0.48 * rnd.y) * bokehMix;
            let d = sqrt(d2);
            let rim = exp(-pow((d - r * 0.82) / max(0.025, r * 0.28 * bokeh), 2.0)) * 0.78;
            let body = invSmooth(r * 0.2, r * 1.15, d) * 0.18;
            let spec = invSmooth(0.0, r * 0.36, length(rel - vec2f(-r * 0.34, -r * 0.34))) * 0.85;
            let b = clamp(rim + body + spec, 0.0, 1.0) * (0.55 + 0.45 * rnd.y) * vis;
            acc = max(acc, b);
          }
        }
      }
    }
  }
  return acc;
}

// Tumbling notched blossom petals with exact bounding-box cell culling, 3D flip shading, optical bokeh, and depth occlusion.
fn petalLayerDepth(
  uv: vec2f,
  aspect: f32,
  t: f32,
  grid: f32,
  speedX: f32,
  speedY: f32,
  sizeScale: f32,
  bokeh: f32,
  zMin: f32,
  zMax: f32,
  zTest: f32,
  dp: DepthParams,
  useD: bool
) -> vec4f {
  if (useD && dp.depthStrength >= 0.99 && zTest < zMin * 0.86) {
    return vec4f(0.0);
  }
  let wind = vec2f(-t * speedX, -t * speedY);
  let p = vec2f(uv.x * aspect + uv.y * 0.30, uv.y) * grid + wind;
  let baseCell = floor(p);
  let fP = p - baseCell;
  let effScale = sizeScale * mix(1.0, bokeh, 0.35);
  let softEdge = mix(0.20, 0.29, clamp(bokeh - 1.0, 0.0, 1.0));
  let energyNorm = 1.0 / sqrt(max(1.0, bokeh * 0.9));
  let maxR = effScale * softEdge * 1.35;
  let maxR2 = maxR * maxR;
  let cb = cellBounds(fP, vec2f(maxR + 0.48 - 0.5, maxR + 0.24 - 0.5));
  var out = vec4f(0.0);
  for (var dy: i32 = cb.z; dy <= cb.w; dy++) {
    for (var dx: i32 = cb.x; dx <= cb.y; dx++) {
      let cell = baseCell + vec2f(f32(dx), f32(dy));
      let rnd = hash22(cell);
      if (rnd.x > 0.46) {
        let dropZ = mix(zMin, zMax, fract(rnd.x * 29.3 + rnd.y * 13.1));
        let vis = select(1.0, particleVis(zTest, dropZ, dp), useD);
        if (vis > 0.005) {
          let phase = rnd.y * 6.2831;
          let sway = vec2f(
            sin(t * (1.05 + rnd.x * 0.72) + phase) * 0.36 + cos(t * 0.52 + phase) * 0.12,
            cos(t * (0.85 + rnd.y * 0.50) + phase) * 0.24
          );
          let rel = p - (cell + vec2f(0.5) + sway);
          if (dot(rel, rel) < maxR2) {
            let ang = t * (1.35 + rnd.y * 1.85) + rnd.x * 6.2831;
            let cs = cos(ang);
            let sn = sin(ang);
            let q = vec2f(rel.x * cs - rel.y * sn, rel.x * sn + rel.y * cs);
            let flip = cos(t * (1.55 + rnd.x * 1.35) + phase);
            let tumble = 0.26 + 0.74 * abs(flip);
            // Delicate blossom petal contour with subtle tip notch and curved cup.
            let notch = abs(q.x) * 0.18 * smoothstep(0.0, 0.12, q.y);
            let shaped = vec2f(q.x * 1.04, (q.y - q.x * q.x * 0.42 + notch) / max(0.24, tumble) * 1.92);
            let d = length(shaped) / effScale;
            let petalA = invSmooth(0.10, softEdge, d) * (0.64 + 0.24 * rnd.y) * vis * energyNorm;
            if (petalA > 0.001) {
              let baseRgb = mix(vec3f(0.99, 0.77, 0.84), vec3f(0.95, 0.56, 0.42), rnd.y);
              let litSide = 0.76 + 0.28 * smoothstep(-0.6, 0.8, flip) * tumble;
              out = blendOver(out, baseRgb * litSide, petalA);
            }
          }
        }
      }
    }
  }
  return out;
}

// Bioluminescent fireflies with exact bounding-box cell culling, natural flash cycle, figure-8 flight, and depth occlusion.
fn fireflyLayerDepth(
  uv: vec2f,
  aspect: f32,
  t: f32,
  grid: f32,
  radius: f32,
  bokeh: f32,
  zMin: f32,
  zMax: f32,
  zTest: f32,
  dp: DepthParams,
  useD: bool
) -> vec4f {
  if (useD && dp.depthStrength >= 0.99 && zTest < zMin * 0.86) {
    return vec4f(0.0);
  }
  let p = vec2f(uv.x * aspect, uv.y) * grid + vec2f(0.0, t * 0.06);
  let baseCell = floor(p);
  let fP = p - baseCell;
  let bokehMix = mix(1.0, bokeh, 0.55);
  let haloMul = 2.5 + 0.65 * (bokeh - 1.0);
  let maxR = radius * 1.16 * bokehMix * haloMul;
  let maxR2 = maxR * maxR;
  let cb = cellBounds(fP, vec2f(maxR + 0.48 - 0.5, maxR + 0.43 - 0.5));
  var out = vec4f(0.0);
  for (var dy: i32 = cb.z; dy <= cb.w; dy++) {
    for (var dx: i32 = cb.x; dx <= cb.y; dx++) {
      let cell = baseCell + vec2f(f32(dx), f32(dy));
      let rnd = hash22(cell);
      if (rnd.x > 0.44) {
        let dropZ = mix(zMin, zMax, fract(rnd.x * 31.1 + rnd.y * 17.7));
        let vis = select(1.0, particleVis(zTest, dropZ, dp), useD);
        if (vis > 0.005) {
          let phase = rnd.y * 6.2831;
          let drift = vec2f(
            sin(t * (0.52 + rnd.x * 0.42) + phase) * 0.36 + sin(t * 1.15 + phase * 2.1) * 0.12,
            cos(t * (0.44 + rnd.y * 0.38) + phase * 1.3) * 0.34 + sin(t * 0.88 + phase) * 0.09
          );
          let rel = p - (cell + vec2f(0.5) + drift);
          let d2 = dot(rel, rel);
          if (d2 < maxR2) {
            let d = sqrt(d2);
            // Natural asynchronous blink envelope: sharp rise, warm linger, gentle exponential tail, dark rest.
            let period = 2.6 + rnd.x * 2.8;
            let cyc = fract(t / period + rnd.y * 1.37);
            let rise = smoothstep(0.04, 0.16, cyc);
            let decay = exp(-max(0.0, cyc - 0.16) * 5.2) * (1.0 - smoothstep(0.68, 0.92, cyc));
            let pulse = 0.09 + 0.91 * rise * decay;
            let r = radius * (0.72 + 0.44 * rnd.y) * bokehMix;
            let core = invSmooth(0.0, r * 0.58, d) * pulse * vis;
            let halo = invSmooth(0.0, r * haloMul, d) * pulse * 0.56 * vis;
            if (halo > 0.002) {
              let glowColor = mix(vec3f(0.62, 0.97, 0.38), vec3f(1.0, 0.94, 0.56), clamp(core * 1.45 + rnd.y * 0.25, 0.0, 1.0));
              out = blendScreen(out, glowColor, clamp(core + halo, 0.0, 0.95));
            }
          }
        }
      }
    }
  }
  return out;
}

// Fast luminous RGB-dispersed underwater caustic web using 1 domain warp + dual rotated wave-interference lattices.
fn waterCausticRgb(p: vec2f, t: f32) -> vec3f {
  let warp = vec2f(
    fbm2(p * 0.72 + vec2f(t * 0.14, -t * 0.10)) - 0.47,
    fbm2(p * 0.72 + vec2f(4.3 - t * 0.11, 2.7 + t * 0.13)) - 0.47
  ) * 0.92;
  let q = (p + warp) * 2.15;
  let rotA = mat2x2f(0.84, 0.54, -0.54, 0.84);
  let rotB = mat2x2f(0.42, -0.91, 0.91, 0.42);
  let qa = rotA * q + vec2f(t * 0.55, -t * 0.38);
  let qb = rotB * q * 1.28 + vec2f(-t * 0.42, t * 0.61);
  let disp = vec3f(0.16, 0.0, -0.16);
  let wa = sin(qa.x + disp) * cos(qa.y - disp * 0.7);
  let wb = sin(qb.x - disp * 0.8) * cos(qb.y + disp * 0.9);
  let ridge = clamp(1.0 - abs(wa + wb) * 0.92, vec3f(0.0), vec3f(1.0));
  return ridge * ridge * ridge;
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

// Dynamic 3D light evolution: returns vec4f(dx, dy, energyMul, zPullFrac).
// motionId: 0=steady, 1=breathe, 2=flicker, 3=sweep, 4=orbit, 5=swell, 6=fade, 7=pulse, 8=storm.
fn evalLightDynamics(t: f32, progress: f32, shotSeed: f32, lightCueT: f32, motionId: i32) -> vec4f {
  if (motionId == 1) { // breathe (organic cinema light sway + subtle shadow glide like runtime 3D light)
    return vec4f(
      sin(t * 0.52 + shotSeed) * 0.072,
      cos(t * 0.38 + shotSeed) * 0.036,
      0.88 + 0.20 * sin(t * 1.05 + shotSeed),
      0.03 * sin(t * 0.45 + shotSeed)
    );
  }
  if (motionId == 2) { // flicker
    let fw = 0.50 + 0.24 * sin(t * 6.9 + shotSeed) + 0.16 * sin(t * 12.1 + 1.4) + 0.10 * sin(t * 19.7 + 0.5);
    return vec4f(
      sin(t * 5.7 + shotSeed) * 0.016,
      cos(t * 7.3 + shotSeed) * 0.012,
      0.56 + 0.68 * fw,
      0.025 * (fw - 0.5)
    );
  }
  if (motionId == 3) { // sweep (lighthouse beam / moving torch / passing light)
    let sweepU = select(0.5 - 0.5 * cos(t * 0.85 + shotSeed), 0.5 - 0.5 * cos(3.14159265 * clamp(progress, 0.0, 1.0)), progress >= 0.0);
    let arc = sin(3.14159265 * sweepU);
    return vec4f(
      mix(-0.34, 0.34, sweepU),
      -0.055 * arc,
      0.86 + 0.28 * arc,
      0.06 * arc
    );
  }
  if (motionId == 4) { // orbit (dynamic 3D framing light circling around anchor)
    let ph = t * 0.68 + shotSeed * 1.7;
    return vec4f(
      sin(ph) * 0.19,
      cos(ph * 0.72) * 0.10,
      0.92 + 0.18 * sin(ph * 1.3),
      0.08 * sin(ph * 0.6)
    );
  }
  if (motionId == 5) { // swell (monotonic build from dim to bright across shot)
    let p = select(fract(t * 0.22), clamp(progress, 0.0, 1.0), progress >= 0.0);
    let ease = smoothstep(0.0, 0.88, p);
    return vec4f(0.0, -0.02 * ease, mix(0.24, 1.32, ease), 0.06 * ease);
  }
  if (motionId == 6) { // fade (monotonic dim across shot)
    let p = select(fract(t * 0.22), clamp(progress, 0.0, 1.0), progress >= 0.0);
    let ease = smoothstep(0.0, 0.92, p);
    return vec4f(0.0, 0.02 * ease, mix(1.18, 0.18, ease), -0.04 * ease);
  }
  if (motionId == 7) { // pulse (rhythmic beacon / acoustic / bioluminescent surge)
    let wave = pow(0.5 + 0.5 * sin(t * 2.15 + shotSeed - 1.2), 2.1);
    return vec4f(sin(t * 0.45) * 0.015, cos(t * 0.38) * 0.012, 0.42 + 0.82 * wave, 0.04 * wave);
  }
  if (motionId == 8) { // storm (lightning/electrical surges)
    let env = lightningEnvelope(t, shotSeed, lightCueT);
    return vec4f((env.y - 0.5) * 0.18, -0.03 * env.x, 0.20 + clamp(env.x * 2.6, 0.0, 1.45), 0.08 * env.x);
  }
  if (motionId == 9) { // clouds (drifting overhead cloud canopy modulation)
    return vec4f(sin(t * 0.22 + shotSeed) * 0.04, 0.0, 0.92 + 0.16 * sin(t * 0.55 + shotSeed), 0.0);
  }
  if (motionId == 10) { // day_to_night (sun arcs down across shot)
    let p = select(fract(t * 0.18), clamp(progress, 0.0, 1.0), progress >= 0.0);
    return vec4f(mix(-0.28, 0.34, p), mix(0.0, 0.34, p * p), mix(1.18, 0.42, smoothstep(0.12, 0.92, p)), 0.0);
  }
  if (motionId == 11) { // night_to_day (sun climbs up across shot)
    let p = select(fract(t * 0.18), clamp(progress, 0.0, 1.0), progress >= 0.0);
    return vec4f(mix(-0.34, 0.24, p), mix(0.32, 0.0, smoothstep(0.0, 0.85, p)), mix(0.42, 1.18, smoothstep(0.08, 0.88, p)), 0.0);
  }
  return vec4f(0.0, 0.0, 1.0, 0.0);
}

fn computeDistortion(
  sceneUv: vec2f,
  aspect: f32,
  t: f32,
  cueT: f32,
  lightCueT: f32,
  atmo: u32,
  light: u32,
  shake: f32,
  shotSeed: f32,
  cam: vec4f,
  dp: DepthParams,
  zOcc: f32,
  useD: bool,
  maskMode: f32,
  maskRefZ: f32,
  camOrbit: vec2f
) -> vec3f {
  var offset = vec2f(0.0);
  var ca = shake * 0.0065;
  let auv = vec2f(sceneUv.x * aspect, sceneUv.y);

  if (atmo == 1u) {
    let strata = computeDepthStrata(dp, maskMode, maskRefZ, zOcc, useD);
    let uv0 = pointerParticleWarp(planeParallaxUv(sceneUv, cam, strata.z0, dp, camOrbit), aspect, 0.022);
    let ps = strata.persp;
    // Near-lens stratum drives crisp refraction without duplicating all 4 rain strata from renderLayer.
    let r0 = rainLayerDepth(uv0, t, vec2f(15.0 * aspect * ps, 4.8 * ps), 5.4 / sqrt(ps), 0.27, 0.84, 1.25, strata.z0 * 0.72, strata.z0 * 1.12, strata.zTest, dp, useD);
    offset += vec2f(-0.0024, 0.0038) * (r0 * 0.75);
  } else if (atmo == 3u || atmo == 7u) {
    let depthWeight = select(1.0, clamp((zOcc - dp.zP10) / max(2.0, dp.zP90 - dp.zP10), 0.15, 1.0), useD);
    let n = fbm2(auv * 3.5 + vec2f(t * 0.14, -t * 0.18)) - 0.47;
    offset += vec2f(n * 0.0008, n * 0.0005) * smoothstep(0.22, 0.65, depthWeight);
  } else if (atmo == 5u) {
    // Subtle convective heat shimmer rising around warm practical anchor / lower frame.
    let heatAnchor = select(vec2f(0.5, 0.78), dp.warmAnchor.xy, useD && dp.warmAnchor.w > 0.25);
    let prox = invSmooth(0.0, 0.65, length((sceneUv - heatAnchor) * vec2f(aspect * 0.8, 1.0)));
    let rise = smoothstep(-0.25, 0.35, heatAnchor.y - sceneUv.y);
    let depthGate = select(1.0, particleVis(zOcc, dp.subjectZ * 0.85, dp), useD);
    let shimmer = (fbm2(auv * 5.6 + vec2f(sin(t * 1.2) * 0.25, t * 1.15)) - 0.47) * max(prox * rise, smoothstep(0.55, 1.0, sceneUv.y) * 0.32) * depthGate;
    offset += vec2f(shimmer * 0.0020, shimmer * 0.0014);
  } else if (atmo == 9u) {
    let colWeight = select(1.0, mix(0.45, 1.15, clamp((zOcc - dp.zP10) / max(2.5, dp.zP90 - dp.zP10), 0.0, 1.0)), useD);
    let wX = (sin(sceneUv.y * 9.5 + t * 1.35) * 0.0030 + (fbm2(auv * 2.8 + vec2f(t * 0.22, -t * 0.16)) - 0.47) * 0.0024) * colWeight;
    let wY = cos(sceneUv.x * 8.0 + t * 1.1) * 0.0022 * colWeight;
    offset += vec2f(wX, wY);
    ca = max(ca, 0.0014 * colWeight);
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
    let heat = (fbm2(auv * 5.2 + vec2f(sin(t * 1.3) * 0.2, t * 0.95)) - 0.47) * heatMask;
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
  let bright3d = (light == 11u || light == 12u) && u.lightStyleParams.w > 0.5 && u.lightStyleParams.x > 2.5;
  return (light == 1u && distCa > 0.0) || (light == 2u && cueT < 0.45) ||
    light == 3u || light == 5u || light == 8u || light == 10u || bright3d || atmo == 6u || atmo == 9u;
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
    let spotTint = select(vec3f(1.05, 0.95, 0.78), u.lightColorParams.xyz * 1.05, u.lightColorParams.w > 0.5);
    rgb += highlight * spotTint * (0.22 * w);
  } else if (light == 11u) {
    let keyTint = select(vec3f(1.06, 0.90, 0.68), u.lightColorParams.xyz * 1.08, u.lightColorParams.w > 0.5);
    let bloomAmt = selectLevel(i32(round(u.lightStyleParams.x)), 0.16, 0.09, 0.20, 0.34);
    rgb += highlight * keyTint * (bloomAmt * w);
  } else if (light == 12u) {
    let envTint = select(vec3f(0.95, 0.92, 0.88), u.lightColorParams.xyz * 1.05, u.lightColorParams.w > 0.5);
    let bloomAmt = selectLevel(i32(round(u.lightStyleParams.x)), 0.12, 0.07, 0.14, 0.28);
    rgb += highlight * envTint * (bloomAmt * w);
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
  hasDepth: bool,
  isLinear: bool
) -> vec3f {
  var rgb = rgb_in;
  let w = clamp(weight, 0.0, 1.0);
  let hdrMode = u.qualityParams.x > 0.5;
  if (atmo == 9u && hasDepth) {
    let depthSpan = max(2.5, mix(dp.zP50, dp.zP90, 0.55) - dp.zP10);
    let optDepth = clamp(max(0.0, zScene - dp.zP10) / depthSpan, 0.0, 2.2);
    let transmittance = exp(-vec3f(0.55, 0.19, 0.07) * optDepth);
    let rawInscatter = vec3f(0.03, 0.26, 0.40) * (vec3f(1.0) - transmittance) * 0.55;
    let inscatter = select(rawInscatter, srgbToLinear(rawInscatter), isLinear);
    rgb = mix(rgb, rgb * transmittance + inscatter, dp.depthStrength * 0.78 * w);
  }
  if (light == 4u) {
    if (hdrMode) {
      let lin = select(srgbToLinear(rgb), max(rgb, vec3f(0.0)), isLinear);
      let luma = dot(linearToSrgb(min(lin, vec3f(1.0))), vec3f(0.299, 0.587, 0.114));
      let hiKeep = smoothstep(0.62, 0.94, luma);
      let coolMul = mix(vec3f(0.76, 0.88, 1.12), vec3f(1.0), hiKeep * 0.80);
      let graded = lin * mix(vec3f(1.0), coolMul, 0.55 * w);
      rgb = select(linearToSrgb(graded), graded, isLinear);
    } else {
      let luma = dot(rgb, vec3f(0.299, 0.587, 0.114));
      let hiKeep = smoothstep(0.62, 0.94, luma);
      let desat = mix(rgb, vec3f(luma), (0.18 * (1.0 - hiKeep * 0.85)) * w);
      let moonTint = mix(vec3f(0.14, 0.28, 0.54), vec3f(0.86, 0.93, 1.0), smoothstep(0.05, 0.92, luma));
      let shadowWeight = (0.18 * (1.0 - hiKeep * 0.85)) * w;
      rgb = mix(desat, moonTint, shadowWeight);
    }
  } else if (light == 7u) {
    let baseSrgb = select(rgb, linearToSrgb(min(max(rgb, vec3f(0.0)), vec3f(1.0))), isLinear);
    let luma = dot(baseSrgb, vec3f(0.299, 0.587, 0.114));
    let midWeight = 0.35 + 2.6 * luma * (1.0 - luma);
    let frame = floor(t * 24.0);
    let g = hash21(floor(uv * res * 0.5) + vec2f(frame * 13.7, frame * 7.3)) - 0.5;
    let grained = clamp(baseSrgb + vec3f(g * 0.11 * midWeight * w), vec3f(0.0), vec3f(1.0));
    if (isLinear) {
      rgb = srgbToLinear(grained) + max(rgb - vec3f(1.0), vec3f(0.0));
    } else {
      rgb = grained;
    }
  }
  return rgb;
}

struct PointLightTerms {
  ndotl: f32,
  wrapNdotL: f32,
  spec: f32,
  falloff: f32,
  shadow: f32,
  rim: f32,
};

fn evalPointLight3D(
  depthTex: texture_2d<f32>,
  pos: vec3f,
  normal: vec3f,
  lightPos: vec3f,
  texSize: vec2f,
  dp: DepthParams,
  ign: f32,
  hasSceneSeg: bool,
  skyEff: f32,
  falloffDist: f32,
  wrapBias: f32,
  specPow: f32,
  specGain: f32
) -> PointLightTerms {
  let toLight = lightPos - pos;
  let dist3D = max(0.20, length(toLight));
  let lDir = toLight / dist3D;
  let viewDir = normalize(-pos);
  let halfVec = normalize(lDir + viewDir);
  let rawDot = dot(normal, lDir);
  let ndotl = max(0.0, rawDot);
  let wrapNdotL = clamp((rawDot + wrapBias) / (1.0 + wrapBias), 0.0, 1.0);
  let spec = pow(max(0.0, dot(normal, halfVec)), specPow) * specGain;
  let falloff = exp(-dist3D / falloffDist);
  let shadow = select(
    1.0,
    sampleSoftShadow(depthTex, pos, normal, toLight, texSize, dp, ign, hasSceneSeg, true),
    falloff > 0.015 && skyEff < 0.94
  );
  let rim = pow(clamp(1.0 - abs(normal.z), 0.0, 1.0), 2.3) * max(0.0, rawDot + 0.35) * falloff * shadow;
  return PointLightTerms(ndotl, wrapNdotL, spec, falloff, shadow, rim);
}

// Interactive 3D surface-hugging cinema cursor light with precomputed normal+AO and real depth + SAM 3.1 cast shadows.
fn applyCursorLight(
  rgb_in: vec3f,
  screenUv: vec2f,
  res: vec2f,
  texSize: vec2f,
  depthTex: texture_2d<f32>,
  bgTex: texture_2d<f32>,
  normalAoTex: texture_2d<f32>,
  dp: DepthParams,
  cam: vec4f,
  angleRad: f32,
  cachedPx: ParallaxSample,
  hasSceneSeg: bool,
  camOrbit: vec2f
) -> vec3f {
  let probeAmt = clamp(u.pointerParams.z, 0.0, 1.0);
  if (probeAmt <= 0.01 || u.pointerParams.w < 0.5 || u.pointerParams.w > 1.5) {
    return rgb_in;
  }
  let hdrMode = u.qualityParams.x > 0.5;
  let aspect = res.x / max(1.0, res.y);
  let ptrUv = u.pointerParams.xy;
  let dist2D = length((screenUv - ptrUv) * vec2f(aspect, 1.0));
  let ds = select(0.0, dp.depthStrength, dp.hasDepth > 0.5);
  var rgb = select(rgb_in, linearToSrgb(tonemapHdr(rgb_in)), hdrMode);

  if (ds > 0.01) {
    var px = cachedPx;
    if (!px.valid) {
      let worldUv = cameraUv(screenUv, cam, angleRad, aspect, dp, camOrbit);
      px = resolveParallaxSample(worldUv, res, texSize, depthTex, bgTex, dp, cam, camOrbit);
    }
    if (px.inside > 0.5) {
      let dTuv = px.tuv;
      var zScene = px.zScene;
      if (zScene <= 0.0) {
        zScene = decodeDepthFast(depthTex, dTuv, dp).x;
      }
      let zOcc = select(zScene, snapDepthWithSceneSeg(zScene, dTuv, dp, 0.08), hasSceneSeg);
      let pos = unprojectPos(dTuv, zOcc, texSize, dp.fPxNorm);
      let nAo = sampleNormalAo(normalAoTex, dTuv);
      let normal = nAo.xyz;
      let ao = nAo.w;

      let ptrTexUv = containUv(cameraUv(ptrUv, cam, angleRad, aspect, dp, camOrbit), res, texSize).xy;
      let sampledPtrZ = decodeDepthFast(depthTex, ptrTexUv, dp).x;
      let rawPtrZ = select(sampledPtrZ, u.pointerExtra.z, u.pointerExtra.z > 0.08);
      let lightZ = max(0.28, rawPtrZ - max(0.28, rawPtrZ * 0.18));
      let lightPos = unprojectPos(ptrTexUv, lightZ, texSize, dp.fPxNorm);
      let wetBoost = select(0.0, clamp(-normal.y * 0.75 + 0.25, 0.0, 1.0), u.effectIds.x == 1u);
      let ign = interleavedGradientNoise(screenUv * res);
      let pl = evalPointLight3D(
        depthTex, pos, normal, lightPos, texSize, dp, ign, hasSceneSeg, px.skyScene,
        max(1.5, dp.zP50 * 0.68), 0.18, mix(22.0, 44.0, wetBoost), mix(0.36, 0.72, wetBoost)
      );

      // True cast shadows (behind SAM segments & depth occluders) + attached self-shadows (surfaces facing away from light).
      let castShadow = (1.0 - pl.shadow) * smoothstep(0.01, 0.24, pl.falloff + 0.14);
      let attachedShadow = (1.0 - pl.wrapNdotL) * smoothstep(0.06, 0.70, pl.falloff) * 0.44;
      let totalShade = clamp(castShadow * 0.78 + attachedShadow * (0.45 + 0.55 * pl.shadow) + (1.0 - ao) * 0.75, 0.0, 0.80);

      let irradiance = (0.14 + 0.86 * pl.ndotl) * pl.falloff * pl.shadow * ao;
      let farAmbient = mix(vec3f(0.56, 0.61, 0.72), vec3f(1.0), clamp(pl.falloff * 1.35, 0.0, 1.0));
      let shadowTint = mix(vec3f(1.0), vec3f(0.22, 0.26, 0.36), totalShade);
      let origLuma = dot(rgb, vec3f(0.299, 0.587, 0.114));
      let hiKeep = smoothstep(0.74, 0.96, origLuma);
      let baseLit = rgb * mix(vec3f(1.0), mix(farAmbient * shadowTint, vec3f(1.0), hiKeep * 0.65), probeAmt * ds * 0.84);
      let warmKey = vec3f(1.08, 0.90, 0.68);
      let relit = baseLit + (rgb + vec3f(0.05)) * warmKey * ((irradiance * 1.20 + pl.rim * 0.48) * probeAmt * ds);
      let specCol = vec3f(1.0, 0.95, 0.85) * (pl.spec * pl.falloff * pl.shadow * probeAmt * ds);
      let coreGlow = vec3f(1.0, 0.91, 0.74) * (invSmooth(0.0, 0.14, dist2D) * 0.14 * probeAmt * (0.25 + 0.75 * pl.shadow));
      let outRgb = clamp(max(baseLit, softClipKnee(relit + specCol + coreGlow, 0.88)), vec3f(0.0), vec3f(1.0));
      return select(outRgb, srgbToLinear(outRgb), hdrMode);
    }
  }
  let fallbackGlow = invSmooth(0.0, 0.42, dist2D) * 0.22 * probeAmt;
  let outRgb = clamp(rgb + vec3f(1.0, 0.90, 0.74) * fallbackGlow * (vec3f(1.0) - rgb), vec3f(0.0), vec3f(1.0));
  return select(outRgb, srgbToLinear(outRgb), hdrMode);
}

// Sample a still texture with 2.5D relief parallax, adaptive IGN-rotated optical thin-lens bokeh, UV refraction, CA, bloom, and grading.
// Returns both the shaded color and a complete ParallaxSample (including zCenter/skyCenter) so downstream passes skip redundant ray-marches & depth loads.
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
  applyGrading: bool,
  hasSceneSeg: bool,
  camOrbit: vec2f,
  allowCrisp: bool
) -> SceneResult {
  let aspect = res.x / max(1.0, res.y);
  let frameMask = containUvRaw(uv, res, texSize).z;
  let camUv = cameraUv(uv, cam, angleRad, aspect, dp, camOrbit);
  let hasDepth = dp.hasDepth > 0.5 && dp.depthStrength > 0.01;
  var zPreDist = dp.subjectZ;
  if (hasDepth && (atmo == 1u || atmo == 3u || atmo == 5u || atmo == 7u || atmo == 9u)) {
    let baseCuv = containUv(camUv, res, texSize);
    if (baseCuv.z > 0.5) {
      zPreDist = decodeDepthFast(depthTex, baseCuv.xy, dp).x;
      if (hasSceneSeg) {
        zPreDist = snapDepthWithSceneSeg(zPreDist, baseCuv.xy, dp, 0.04);
      }
    }
  }
  let dist = computeDistortion(camUv, aspect, t, cueT, lightCueT, atmo, light, cam.w, shotSeed, cam, dp, zPreDist, hasDepth, 0.0, 0.0, camOrbit);
  let warpedUv = camUv + dist.xy;
  let mapped = parallaxContainUv(warpedUv, res, texSize, depthTex, bgTex, dp, cam, camOrbit);
  let tuv = mapped.tuv;
  let inside = select(mapped.inside, frameMask, cam.z >= 0.999);

  let radial = (uv - vec2f(0.5)) * dist.z;
  var rgb = sampleRgbWithCa(tex, tuv, radial, dist.z);
  if (allowCrisp && u.qualityParams.z > 0.5) {
    rgb = sampleCrispStill(tex, tuv, texSize, rgb);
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
      bgRgb = sampleRgbWithCa(tex, mapped.bgUv, radial, dist.z);
    }
    rgb = mix(rgb, bgRgb, mapped.disocc);
  }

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
  let opticalDof = hasDepth && (camBlur > 0.001 || rackActive > 0.5 || dp.focusZ > 0.0);
  let needsBloom = applyGrading && u.qualityParams.y < 0.5 && effectNeedsBloom(atmo, light, dist.z, cueT);

  if ((needsBloom || camBlur > 0.001 || opticalDof) && inside > 0.0) {
    let linBlur = u.qualityParams.x > 0.5;
    let pxStep = vec2f(1.0) / max(vec2f(64.0), res);
    let dofBaseUv = select(tuv, mapped.bgUv, useBgForDof);
    var blur = rgb;
    var ranBlur = false;

    if (opticalDof) {
      let blurAmt = clamp(camBlur, 0.0, 1.0);
      let zFocus = mix(select(dp.subjectZ, dp.focusZ, dp.focusZ > 0.0), dp.rackStartZ, blurAmt);
      let invRange = max(0.0, dp.invMax - dp.invMin);
      // Wide/distant vistas (e.g. 12m..45m) naturally sit near hyperfocal infinity; scale DoF with real depth separation.
      let sceneDofGain = smoothstep(0.055, 0.22, invRange);
      // Generous physical in-focus depth band so the focused subject & plane remain 100% tack-sharp and skip DoF taps.
      let focalDeadzone = max(0.085, invRange * 0.20);
      let invSpread = max(0.22, invRange * 0.72);
      let invC = 1.0 / max(zCenter, 0.1);
      let invF = 1.0 / max(zFocus, 0.1);
      let coc = smoothstep(focalDeadzone, focalDeadzone + invSpread, abs(invC - invF)) * dp.depthStrength * sceneDofGain;
      if (coc >= 0.05) {
        let dofRadius = pxStep * coc * mix(5.8, 9.8, blurAmt);
        let ang = interleavedGradientNoise(uv * res) * 6.2831853;
        let cs = cos(ang);
        let sn = sin(ang);
        let centerWeight = select(0.0, 0.25, coc < 0.35);
        var centerAcc = rgb;
        if (linBlur) {
          centerAcc = srgbToLinear(rgb);
        }
        var dofSum = centerAcc * centerWeight;
        var dofWeight = max(0.0001, centerWeight);
        for (var i: i32 = 0; i < 8; i++) {
          let tap = VOGEL8[i];
          let rotTap = vec2f(tap.x * cs - tap.y * sn, tap.x * sn + tap.y * cs);
          let sUv = mirrorClampUv(dofBaseUv + rotTap * dofRadius);
          var tapRgb: vec3f;
          var tapZ: f32;
          var tapInvZ: f32;
          if (useBgForDof) {
            let bgTap = textureSampleLevel(bgTex, texSampler, sUv, 0.0);
            tapRgb = select(textureSampleLevel(tex, texSampler, sUv, 0.0).rgb, bgTap.rgb, bgTap.a > 0.003);
            tapZ = zCenter;
            tapInvZ = invC;
          } else {
            tapRgb = textureSampleLevel(tex, texSampler, sUv, 0.0).rgb;
            let zInv = decodeDepthZInvDims(depthTex, sUv, depthDims, dp);
            tapZ = zInv.x;
            tapInvZ = zInv.y;
          }
          let tapCoc = smoothstep(focalDeadzone, focalDeadzone + invSpread, abs(tapInvZ - invF));
          let tapLuma = dot(tapRgb, vec3f(0.299, 0.587, 0.114));
          let bokehBoost = 1.0 + smoothstep(0.80, 0.99, tapLuma) * coc * 0.28;
          // Depth-respecting bleed rejection: never bleed sharp foreground onto blurry background or far blur onto near edge.
          let isTapCloser = tapZ < zCenter * 0.88;
          let isTapFarther = tapZ > zCenter * 1.12;
          var depthW = 0.30 + 0.70 * tapCoc;
          if (isTapCloser) {
            depthW = max(0.03, tapCoc);
          } else if (isTapFarther && coc < 0.35) {
            depthW = 0.04;
          }
          let w = depthW * bokehBoost;
          var tapAcc = tapRgb;
          if (linBlur) {
            tapAcc = srgbToLinear(tapRgb);
          }
          dofSum += tapAcc * w;
          dofWeight += w;
        }
        let dofMix = smoothstep(0.05, 0.42, coc) * 0.84;
        if (linBlur) {
          let blurLin = dofSum / dofWeight;
          blur = linearToSrgb(blurLin);
          rgb = linearToSrgb(mix(centerAcc, blurLin, dofMix));
        } else {
          blur = dofSum / dofWeight;
          rgb = mix(rgb, blur, dofMix);
        }
        ranBlur = true;
      }
    }

    if (!ranBlur && (needsBloom || (camBlur > 0.001 && !opticalDof))) {
      let maxRadius = pxStep * (9.5 + camBlur * 16.0);
      var bSum = vec3f(0.0);
      for (var i: i32 = 0; i < 4; i++) {
        let sUv = mirrorClampUv(dofBaseUv + VOGEL8[i * 2] * maxRadius);
        var bTap: vec3f;
        if (useBgForDof) {
          let bgTap = textureSampleLevel(bgTex, texSampler, sUv, 0.0);
          bTap = select(textureSampleLevel(tex, texSampler, sUv, 0.0).rgb, bgTap.rgb, bgTap.a > 0.003);
        } else {
          bTap = textureSampleLevel(tex, texSampler, sUv, 0.0).rgb;
        }
        if (linBlur) {
          bSum += srgbToLinear(bTap);
        } else {
          bSum += bTap;
        }
      }
      if (linBlur) {
        let blurLin = bSum * 0.25;
        blur = linearToSrgb(blurLin);
        if (camBlur > 0.001 && !opticalDof) {
          rgb = linearToSrgb(mix(srgbToLinear(rgb), blurLin, clamp(camBlur * 0.80, 0.0, 0.80)));
        }
      } else {
        blur = bSum * 0.25;
        if (camBlur > 0.001 && !opticalDof) {
          rgb = mix(rgb, blur, clamp(camBlur * 0.80, 0.0, 0.80));
        }
      }
    }

    if (applyGrading && needsBloom) {
      rgb = applyHighlightBloom(rgb, blur, t, cueT, lightCueT, atmo, light, shotSeed, 1.0);
    }
  }

  if (inside > 0.0 && applyGrading) {
    rgb = applyColorGrade(rgb, uv, res, t, atmo, light, 1.0, zCenter, dp, hasDepth, false);
  }

  let undistorted = abs(dist.x) + abs(dist.y) < 1e-6;
  let effUv = mix(tuv, mapped.bgUv, step(0.5, mapped.disocc));
  let px = ParallaxSample(effUv, mapped.inside, zCenter, skyCenter, undistorted);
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
  normalAoTex: texture_2d<f32>,
  texSize: vec2f,
  dp: DepthParams,
  layerAnchor: vec4f,
  maskMode: f32,
  maskRefZ: f32,
  hasMask: bool,
  hasSceneSeg: bool,
  cachedPx: ParallaxSample,
  camOrbit: vec2f
) -> LayerOut {
  let aspect = res.x / max(1.0, res.y);
  let worldUv = cameraUv(screenUv, cam, angleRad, aspect, dp, camOrbit);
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
  let needDepth = (ds > 0.01 || hasSceneSeg) && (atmo > 0u || (light > 0u && light != 6u && light != 9u));
  if (needDepth) {
    if (cachedPx.valid) {
      dTuv = cachedPx.tuv;
      dInside = cachedPx.inside;
      if (dInside > 0.5 && ds > 0.01) {
        if (cachedPx.zScene > 0.0) {
          zScene = cachedPx.zScene;
          skyScene = cachedPx.skyScene;
        } else {
          let tap = decodeDepthFast(depthTex, dTuv, dp);
          zScene = tap.x;
          skyScene = tap.y;
        }
      }
    } else {
      let px = resolveParallaxSample(worldUv, res, texSize, depthTex, bgTex, dp, cam, camOrbit);
      dTuv = px.tuv;
      dInside = px.inside;
      if (ds > 0.01) {
        zScene = px.zScene;
        skyScene = px.skyScene;
      }
    }
  }
  let useD = ds > 0.01 && dInside > 0.5;
  var surf = SurfaceInfo(zScene, zScene, skyScene, 0.0, 0.0, 0.0, 0.0, 0.0);
  if (needDepth) {
    surf = resolveSurfaceInfo(depthTex, dTuv, zScene, skyScene, dp, useD, maskMode, hasMask, hasSceneSeg && dInside > 0.5, atmo == 1u);
  }
  let zOcc = surf.zOcc;
  let skyEff = surf.sky;
  let ign = interleavedGradientNoise(screenUv * res);

  // Lazy precomputed normal+AO cache & rain surface wetness gloss shared between atmosphere and lighting passes.
  var normalCached = vec3f(0.0, 0.0, -1.0);
  var aoCached = 1.0;
  var hasNormal = false;
  var wetGloss = 0.0;

  // --- Atmosphere Pass ---
  if (atmo > 0u) {
    let strata = computeDepthStrata(dp, maskMode, maskRefZ, zOcc, useD);
    let zNear = strata.z0;
    let zMid1 = strata.z1;
    let zMid = strata.z2;
    let zFar = strata.z3;
    let ps = strata.persp;
    let zTest = strata.zTest;
    let uvNear = planeParallaxUv(worldUv, cam, zNear, dp, camOrbit);
    let uvMid1 = planeParallaxUv(worldUv, cam, zMid1, dp, camOrbit);
    let uvMid = planeParallaxUv(worldUv, cam, zMid, dp, camOrbit);
    let uvFar = planeParallaxUv(worldUv, cam, zFar, dp, camOrbit);
    let bokehNear = planeBokehScale(zNear, dp);
    let bokehMid1 = planeBokehScale(zMid1, dp);
    let bokehMid = planeBokehScale(zMid, dp);
    let bokehFar = planeBokehScale(zFar, dp);

    if (atmo == 1u) { // True 3D spatial rain: sparse foreground air -> dense depth/SAM-occluded midground & far curtains + 3D world-space floor puddles + character top-contour spray + wet vertical walls
    let p0 = pointerParticleWarp(uvNear, aspect, 0.024);
    let p1 = pointerParticleWarp(uvMid1, aspect, 0.016);
    let p2 = pointerParticleWarp(uvMid, aspect, 0.009);
    let isInside = maskMode > 0.5 && maskMode < 1.5;

    // Metric perspective scaling per stratum so far rain is genuinely finer/slower than foreground drops.
    let refZ = max(1.2, dp.subjectZ);
    let s0Persp = select(1.0, clamp(zNear / refZ, 0.68, 1.25), useD) * ps;
    let s1Persp = select(1.0, clamp(zMid1 / refZ, 0.85, 1.65), useD) * ps;
    let s2Persp = select(1.0, clamp(zMid / refZ, 1.15, 2.55), useD) * ps;
    let s3Persp = select(1.0, clamp(zFar / refZ, 1.55, 3.60), useD) * ps;

    var rUvs = array<vec2f, 4>(p0, p1 + vec2f(0.37, 0.19), p2 + vec2f(0.61, 0.41), uvFar + vec2f(0.83, 0.67));
    var rScales = array<vec2f, 4>(
      vec2f(15.0 * s0Persp, 4.8 * s0Persp),
      vec2f(27.0 * s1Persp, 8.6 * s1Persp),
      vec2f(34.0 * s2Persp, 11.2 * s2Persp),
      vec2f(42.0 * s3Persp, 14.0 * s3Persp)
    );
    // Rebalanced 3D volume: ultra-sparse soft-bokeh near-lens drops (0.15) so characters stay crisp,
    // subject-straddling near-mid drops (0.28), rich midground storm curtain behind foreground subjects (0.36), fine far sheets (0.28).
    var rParams = array<vec4f, 4>(
      vec4f(5.4 / sqrt(max(0.5, s0Persp)), 0.27, 0.87, 0.15),
      vec4f(4.2 / sqrt(max(0.5, s1Persp)), 0.25, 0.62, 0.28),
      vec4f(3.3 / sqrt(max(0.5, s2Persp)), 0.23, 0.46, 0.36),
      vec4f(2.4 / sqrt(max(0.5, s3Persp)), 0.21, 0.38, 0.28)
    );
    var rBokeh = array<f32, 4>(max(1.28, bokehNear * 1.24), bokehMid1, bokehMid, bokehFar);
    let z0Min = select(zNear * 0.72, zNear, maskMode >= 0.5);
    let z1Min = select(max(zNear * 1.06, dp.subjectZ * 0.92), zMid1 * 0.94, maskMode >= 0.5);
    let z2Min = select(max(zMid1, dp.subjectZ * 1.05), zMid * 0.96, maskMode >= 0.5);
    let z2Max = mix(zMid, zFar, 0.55);
    var rZMin = array<f32, 4>(z0Min, z1Min, z2Min, mix(zMid, zFar, 0.45));
    var rZMax = array<f32, 4>(zNear * 1.14, max(z1Min + 0.35, zMid), max(z2Min + 0.5, z2Max), zFar * 1.14);
    var rainSum = 0.0;
    for (var k: i32 = 0; k < 4; k++) {
      let rp = rParams[k];
      let sc = vec2f(rScales[k].x * aspect, rScales[k].y);
      rainSum += rainLayerDepth(rUvs[k], t, sc, rp.x, rp.y, rp.z, rBokeh[k], rZMin[k], rZMax[k], zTest, dp, useD) * rp.w;
    }
    let rainA = clamp(rainSum, 0.0, 0.72);
    // Raindrops catch practical warm lights (lamps/lanterns) and storm sky direction.
    var rainCol = vec3f(0.76, 0.87, 0.98);
    var warmRainCatch = 0.0;
    if (useD) {
      warmRainCatch = invSmooth(0.0, 0.58, length((worldUv - dp.warmAnchor.xy) * vec2f(aspect, 1.0))) * dp.warmAnchor.w;
      let skyCatch = invSmooth(0.0, 1.05, length((worldUv - dp.skyDir) * vec2f(aspect, 1.0))) * 0.22;
      rainCol = mix(rainCol, vec3f(1.0, 0.91, 0.76), clamp(warmRainCatch * 0.58, 0.0, 0.55));
      rainCol += vec3f(0.08, 0.10, 0.12) * skyCatch;
    }
    over = blendOver(over, rainCol, rainA);

    if (isInside) {
      let beads = rainGlassBeads(worldUv, aspect, t);
      scr = addScreen(scr, rainCol * 1.08, clamp(beads * 0.22, 0.0, 0.26));
    }
    if (useD || surf.topEdge > 0.01) {
      let distFade = select(0.85, exp(-max(0.0, zOcc - dp.zP10) / max(4.0, dp.zP90 * 0.90)), useD);
      let openSuppress = 1.0 - surf.openCov;
      let shelterFactor = 1.0 - surf.sheltered;
      var floorSplash = 0.0;
      var wetFloorSheen = 0.0;
      var charRimGlint = 0.0;
      var wallRunnel = 0.0;
      var charTopSplash = 0.0;

      if (useD && !isInside) {
        let pos3D = unprojectPos(dTuv, zOcc, texSize, dp.fPxNorm);
        let nAo = sampleNormalAo(normalAoTex, dTuv);
        normalCached = nAo.xyz;
        aoCached = nAo.w;
        hasNormal = true;
        let notSky = 1.0 - smoothstep(0.22, 0.72, skyEff);
        let upFacing = smoothstep(0.40, 0.78, -normalCached.y) * notSky * openSuppress;
        let notChar = 1.0 - smoothstep(0.15, 0.55, surf.charCov);
        let floorMask = upFacing * notChar * shelterFactor;
        let vertMask = (1.0 - smoothstep(0.18, 0.52, abs(normalCached.y))) * notSky * openSuppress * notChar * shelterFactor;
        let fresnel = pow(clamp(1.0 - abs(normalCached.z), 0.0, 1.0), 2.1);

        // 1) Horizontal floors / ground / tables: true 3D world-space (pos.x, pos.z) perspective puddle ripples & wet sheen.
        let splashAngleFade = smoothstep(0.50, 0.80, -normalCached.y);
        let vistaFade = 1.0 - smoothstep(7.0, 14.0, dp.zP25);
        if (floorMask > 0.01) {
          floorSplash = rainFloorSplash3D(pos3D.xz, t, zOcc, dp) * floorMask * splashAngleFade * vistaFade * distFade * ds;
          wetFloorSheen = floorMask * (0.04 + 0.10 * fresnel + 0.08 * warmRainCatch) * distFade * ds * vistaFade;
          // Dampen exposed wet ground slightly to add realistic wet-surface contrast under specular ripples.
          ambient *= mix(vec3f(1.0), vec3f(0.94, 0.95, 0.98), floorMask * distFade * ds * 0.22);
        }
        // 2) Characters & foreground solid objects: wet-shoulder rim glint + crown/shoulder impact spray (NO flat floor puddles!).
        let charTop = upFacing * surf.charCov * shelterFactor;
        charTopSplash = rainEdgeSplash(dTuv, aspect, t * 1.1) * charTop * distFade * ds;
        charRimGlint = fresnel * (0.25 + 0.75 * clamp(-normalCached.y + 0.45, 0.0, 1.0)) * max(surf.solidCov, upFacing * 0.65) * notSky * openSuppress * 0.13 * distFade * ds;
        // 3) Vertical & sloped architectural walls: tangent-plane gravity-aligned damp runnels with droplet beads.
        let wallDistFade = (1.0 - smoothstep(max(4.5, dp.subjectZ * 1.15), min(11.0, max(7.5, dp.subjectZ * 1.85)), zOcc)) * vistaFade;
        if (vertMask > 0.02 && wallDistFade > 0.01) {
          wallRunnel = rainWallRunnels3D(pos3D, normalCached, t, dp) * vertMask * wallDistFade * distFade * ds * 0.11;
        }
        // Wet surface gloss feeds into lighting passes for crisp specular reflections on wet floors, shoulders, and walls.
        wetGloss = clamp((floorMask * 0.92 + charTop * 0.78 + vertMask * 0.36 + surf.topEdge * 0.50) * distFade * ds, 0.0, 1.0);
      }
      // 4) Top silhouette contours (heads, shoulders, umbrellas, roof eaves, awnings): bouncing impact spray.
      let contourSplash = rainEdgeSplash(dTuv, aspect, t) * surf.topEdge * distFade * openSuppress * select(0.75, ds, useD);
      let impactCol = mix(vec3f(0.84, 0.92, 1.0), rainCol, 0.48);
      let impactAmt = clamp(floorSplash * 0.36 + wetFloorSheen + contourSplash * 0.40 + charTopSplash * 0.36 + charRimGlint + wallRunnel, 0.0, 0.48);
      scr = addScreen(scr, impactCol, impactAmt);
    }

    let mistNoise = 0.84 + 0.32 * noise2(vec2f(uvFar.x * aspect * 3.0 + t * 0.24, uvFar.y * 4.0));
    let groundFog = select(1.0, 0.18 + 0.82 * (1.0 - exp(-1.95 * max(0.0, zTest - strata.zFloor) / max(2.5, zFar - strata.zFloor))), useD);
    let mist = (smoothstep(0.62, 1.0, screenUv.y) * 0.055 + select(0.0, groundFog * 0.065 * (1.0 - skyEff * 0.68), useD)) * mistNoise * groundFog;
    over = blendOver(over, vec3f(0.71, 0.81, 0.91), clamp(mist, 0.0, 0.14));
  } else if (atmo == 2u) { // 4-strata per-flake depth & SAM-occluded swirling snow + optical DoF bokeh + winter distance haze
    let p0 = pointerParticleWarp(uvNear, aspect, 0.032);
    let p1 = pointerParticleWarp(uvMid1, aspect, 0.020);
    let p2 = pointerParticleWarp(uvMid, aspect, 0.011);
    let spdScale = 1.0 / sqrt(ps);
    var sUvs = array<vec2f, 4>(p0 + vec2f(0.19, 0.71), p1 + vec2f(0.07, 0.33), p2 + vec2f(0.41, 0.23), uvFar + vec2f(0.67, 0.51));
    var sGridSpd = array<vec4f, 4>(
      vec4f(5.8, 0.26, 0.78, 0.85),
      vec4f(9.8, 0.20, 0.58, 0.68),
      vec4f(15.5, 0.14, 0.42, 0.52),
      vec4f(23.0, 0.09, 0.28, 0.38)
    );
    var sShape = array<vec4f, 4>(
      vec4f(0.19, 2.55 + 0.55 * (bokehNear - 1.0), 0.56, 0.44),
      vec4f(0.15, 2.25, 0.42, 0.68),
      vec4f(0.12, 2.10, 0.38, 0.52),
      vec4f(0.095, 1.95, 0.36, 0.36)
    );
    var sBokeh = array<f32, 4>(bokehNear, bokehMid1, bokehMid, bokehFar);
    var sZMin = array<f32, 4>(zNear * 0.78, zNear * 1.05, zMid1, zMid);
    var sZMax = array<f32, 4>(zNear * 1.18, zMid1, zMid, zFar * 1.15);
    var snowSum = 0.0;
    for (var k: i32 = 0; k < 4; k++) {
      let gs = sGridSpd[k];
      let sh = sShape[k];
      let bk = sBokeh[k];
      let dotS = particleDotsDepth(sUvs[k], aspect, t, gs.x * ps, gs.y * spdScale, gs.z * spdScale, gs.w, sh.x * bk, sh.y, sh.z, 0.14, bk, sZMin[k], sZMax[k], zTest, dp, useD);
      snowSum += dotS.x * sh.w;
    }
    let snowA = clamp(snowSum, 0.0, 0.92);
    var snowCol = vec3f(0.94, 0.97, 1.0);
    if (useD) {
      let warmFlake = invSmooth(0.0, 0.55, length((worldUv - dp.warmAnchor.xy) * vec2f(aspect, 1.0))) * dp.warmAnchor.w;
      snowCol = mix(snowCol, vec3f(1.0, 0.95, 0.88), clamp(warmFlake * 0.45, 0.0, 0.40));
      let frostHaze = (1.0 - exp(-1.15 * max(0.0, zTest - zMid1) / max(3.0, zFar - zMid1))) * (1.0 - skyEff * 0.72) * 0.11 * ds;
      over = blendOver(over, vec3f(0.84, 0.90, 0.97), clamp(frostHaze, 0.0, 0.16));
    }
    over = blendOver(over, snowCol, snowA);
  } else if (atmo == 3u) { // Multi-strata 3D curl-warped Beer-Lambert volumetric fog + SAM-snapped edges + dual light scattering
    let midAuv = vec2f(uvMid.x * aspect, uvMid.y);
    let farAuv = vec2f(uvFar.x * aspect, uvFar.y);
    let curl = vec2f(
      fbm2(midAuv * 1.6 + vec2f(t * 0.035, 1.7)) - 0.47,
      fbm2(midAuv * 1.6 + vec2f(5.3, -t * 0.028)) - 0.47
    ) * 0.24;
    let n1 = fbm((midAuv + curl) * 2.1 + vec2f(t * 0.068, sin(t * 0.12) * 0.045));
    let n2 = fbm3((farAuv - curl * 0.45) * 3.3 + vec2f(-t * 0.044, 2.4 + cos(t * 0.09) * 0.04)) * 1.0714;
    let fogMask = smoothstep(0.20, 0.95, worldUv.y);
    let legacyDensity = smoothstep(0.30, 0.82, n1 * 0.62 + n2 * 0.38) * fogMask * 0.42;
    var density = legacyDensity;
    var fogCol = vec3f(0.84, 0.90, 0.93);
    if (useD) {
      let zStart = strata.zFloor;
      let depthSpan = max(2.0, dp.zP90 - zStart);
      let beer = 1.0 - exp(-2.40 * max(0.0, zTest - zStart) / depthSpan);
      let skyAtten = mix(1.0, 0.24, smoothstep(0.35, 0.90, skyEff));
      let heightHug = 0.28 + 0.72 * smoothstep(0.08, 0.92, worldUv.y);
      let strataN = mix(n1, n2, smoothstep(zMid, zFar, zTest));
      let volumetric = smoothstep(0.18, 0.76, strataN * 0.70 + n1 * 0.30) * heightHug * beer * skyAtten * 0.66;
      density = mix(legacyDensity, volumetric, ds);
      let warmNear = invSmooth(0.0, 0.65, length((worldUv - dp.warmAnchor.xy) * vec2f(aspect, 1.0))) * dp.warmAnchor.w;
      let skyGlow = invSmooth(0.0, 0.95, length((worldUv - dp.skyDir) * vec2f(aspect, 1.0))) * (0.45 + 0.55 * beer);
      fogCol = mix(vec3f(0.79, 0.87, 0.94), vec3f(0.96, 0.87, 0.74), clamp(warmNear * 0.48, 0.0, 0.48));
      fogCol = mix(fogCol, vec3f(0.90, 0.94, 0.98), clamp(skyGlow * 0.25, 0.0, 0.25));
    }
    over = blendOver(over, fogCol, density);
  } else if (atmo == 4u) { // 3-strata per-mote depth & SAM-occluded floating dust with specular twinkle & key-light illumination
    let p0 = pointerParticleWarp(uvNear, aspect, 0.028);
    let p1 = pointerParticleWarp(uvMid1, aspect, 0.016);
    let spdScale = 1.0 / sqrt(ps);
    var dUvs = array<vec2f, 3>(p0, p1 + vec2f(0.19, 0.61), uvFar + vec2f(0.29, 0.53));
    var dGrid = array<vec4f, 3>(vec4f(8.8, 0.04, -0.11, 0.82), vec4f(13.0, -0.03, -0.09, 0.68), vec4f(18.5, 0.02, -0.06, 0.52));
    var dShape = array<vec4f, 3>(vec4f(0.11, 2.35 + 0.45 * (bokehNear - 1.0), 0.48, 0.42), vec4f(0.088, 2.15, 0.40, 0.34), vec4f(0.070, 2.0, 0.38, 0.24));
    var dBokeh = array<f32, 3>(bokehNear, bokehMid1, bokehFar);
    var dZMin = array<f32, 3>(zNear * 0.80, zNear * 1.05, zMid);
    var dZMax = array<f32, 3>(zNear * 1.25, zMid, zFar * 1.15);
    var dustSum = 0.0;
    for (var k: i32 = 0; k < 3; k++) {
      let gs = dGrid[k];
      let sh = dShape[k];
      let bk = dBokeh[k];
      dustSum += particleDotsDepth(dUvs[k], aspect, t, gs.x * ps, gs.y * spdScale, gs.z * spdScale, gs.w, sh.x * bk, sh.y, sh.z, 0.38, bk, dZMin[k], dZMax[k], zTest, dp, useD).x * sh.w;
    }
    let skyCatch = select(1.0, 0.68 + 0.52 * invSmooth(0.0, 0.88, length((worldUv - dp.skyDir) * vec2f(aspect, 1.0))), useD);
    let warmCatch = select(0.0, invSmooth(0.0, 0.62, length((worldUv - dp.warmAnchor.xy) * vec2f(aspect, 1.0))) * dp.warmAnchor.w, useD);
    let dustCol = mix(vec3f(1.0, 0.92, 0.74), vec3f(1.0, 0.84, 0.56), clamp(warmCatch * 0.65, 0.0, 0.65));
    let dustA = clamp(dustSum * (skyCatch + warmCatch * 0.45), 0.0, 0.68);
    scr = addScreen(scr, dustCol, dustA);
  } else if (atmo == 5u) { // 3-strata velocity-stretched buoyant embers + per-spark depth & SAM occlusion + warm updraft glow
    let p0 = pointerParticleWarp(uvNear, aspect, 0.028);
    let p1 = pointerParticleWarp(uvMid1, aspect, 0.016);
    let spdScale = 1.0 / sqrt(ps);
    var eUvs = array<vec2f, 3>(uvMid + vec2f(0.59, 0.43), p1 + vec2f(0.31, 0.17), p0);
    var eCfg = array<vec4f, 3>(vec4f(20.0, 0.46, 0.22, 0.085), vec4f(13.5, 0.66, 0.28, 0.105), vec4f(8.8, 0.88, 0.36, 0.13));
    var eBokeh = array<f32, 3>(bokehMid, bokehMid1, bokehNear);
    var eGain = array<f32, 3>(0.65, 0.86, 1.0);
    var eZMin = array<f32, 3>(zMid, zNear * 1.05, zNear * 0.78);
    var eZMax = array<f32, 3>(zFar, zMid, zNear * 1.25);
    for (var k: i32 = 0; k < 3; k++) {
      let c = eCfg[k];
      let em = emberLayerDepth(eUvs[k], aspect, t, c.x * ps, c.y * spdScale, c.z, c.w, eBokeh[k], eZMin[k], eZMax[k], zTest, dp, useD);
      scr = addScreen(scr, em.rgb, clamp(em.a * eGain[k], 0.0, 0.98));
    }
    let emberGlow = smoothstep(0.66, 1.0, worldUv.y) * (0.045 + 0.02 * sin(t * 5.4)) * select(1.0, particleVis(zTest, zMid, dp) * 0.6 + 0.4, useD);
    scr = addScreen(scr, vec3f(1.0, 0.44, 0.12), emberGlow);
  } else if (atmo == 6u) { // 16-step IGN-jittered depth + SAM-occluded volumetric sunbeams + sunlit dust motes
    let autoOrigin = select(vec2f(0.24, 0.05), dp.skyDir, useD);
    let skyOrigin = select(autoOrigin, layerAnchor.xy, layerAnchor.z > 0.5);
    let sunPos = vec2f(skyOrigin.x * aspect, skyOrigin.y - select(0.10, 0.04, layerAnchor.z > 0.5));
    let delta = wAuv - sunPos;
    let dist = length(delta);
    let angle = atan2(delta.y, delta.x);
    let r1 = fbm3(vec2f(angle * 7.5 + sin(t * 0.16) * 0.22, dist * 1.15 - t * 0.04));
    let r2 = fbm2(vec2f(angle * 14.5 - t * 0.06, dist * 1.9 - t * 0.05));
    let phase = 0.50 + 0.50 * pow(invSmooth(0.0, 1.25, dist / max(0.8, aspect * 0.85)), 1.35);
    let cone = smoothstep(0.06, 0.48, max(0.24, sin(angle))) * invSmooth(0.04, 1.88, dist / max(1.0, aspect * 0.85));
    let baseShafts = (smoothstep(0.32, 0.78, r1) * 0.72 + smoothstep(0.34, 0.72, r2) * 0.36) * cone * phase;
    var shafts = baseShafts;
    var rayTrans = 1.0;
    if (useD && baseShafts > 0.002) {
      let dDims = vec2i(textureDimensions(depthTex));
      var occAccum = 0.0;
      let startTexUv = containUv(skyOrigin, res, texSize).xy;
      let zFarMid = mix(dp.zP50, dp.zP90, 0.5);
      let skyThresh = max(max(zFarMid * 0.92, dp.subjectZ * 1.22), select(0.0, maskRefZ * 1.05, maskMode >= 2.5));
      let samCastShadow = hasMask && maskMode >= 1.5;
      let sceneSegCastShadow = hasSceneSeg && dInside > 0.5;
      for (var s: i32 = 1; s <= 16; s++) {
        let frac = (f32(s) - 0.5 + ign * 0.85) * (1.0 / 16.5);
        let rayUv = mix(dTuv, startTexUv, frac);
        let rayTap = decodeDepthFastDims(depthTex, rayUv, dDims, dp);
        var passOpen = max(rayTap.y, smoothstep(skyThresh * 0.62, skyThresh * 1.12, rayTap.x));
        if (samCastShadow) {
          let mOcc = textureSampleLevel(maskTex, texSampler, rayUv, 0.0).a;
          passOpen *= (1.0 - mOcc * 0.90);
        } else if (sceneSegCastShadow) {
          let sOcc = textureSampleLevel(maskTex, texSampler, rayUv, 0.0);
          if (sOcc.b > 0.12) {
            let zSeg = decodeSceneSegDepth(sOcc, dp);
            let segBlocks = 1.0 - smoothstep(skyThresh * 0.70, skyThresh * 1.10, zSeg);
            passOpen *= (1.0 - smoothstep(0.12, 0.65, sOcc.b) * segBlocks * 0.85);
          }
        }
        occAccum += passOpen;
      }
      rayTrans = occAccum * (1.0 / 16.0);
      let depthMix = smoothstep(strata.zFloor * 0.88, max(zFarMid, strata.zFloor + 1.5), zTest) * (0.28 + 0.72 * rayTrans);
      shafts = baseShafts * mix(1.0, depthMix, ds * 0.90);
    }
    var sunlitMotes = 0.0;
    let moteGate = clamp(shafts * 2.4 * rayTrans, 0.0, 1.0);
    if (moteGate > 0.004) {
      let moteSample = particleDotsDepth(uvMid1, aspect, t * 0.85, 12.5 * ps, 0.02, -0.06, 0.58, 0.078 * bokehMid1, 2.2, 0.44, 0.38, bokehMid1, zNear, zFar, zTest, dp, useD);
      sunlitMotes = moteSample.x * moteGate * 0.34;
    }
    let sourceGlow = invSmooth(0.0, 0.92 * aspect, dist) * 0.14;
    let beamCol = mix(vec3f(1.0, 0.90, 0.68), vec3f(1.0, 0.96, 0.86), clamp(invSmooth(0.0, 0.65 * aspect, dist), 0.0, 1.0));
    scr = addScreen(scr, beamCol, clamp(shafts * 0.42 + sourceGlow + sunlitMotes, 0.0, 0.64));
  } else if (atmo == 7u) { // Multi-strata curl-warped 3D parallax billowing smoke with SAM edges & directional lighting
    let midAuv = vec2f(uvMid.x * aspect, uvMid.y);
    let farAuv = vec2f(uvFar.x * aspect, uvFar.y);
    let warp1 = vec2f(fbm2(midAuv * 2.1 + vec2f(0.0, t * 0.13)) - 0.47, fbm2(midAuv * 2.1 + vec2f(4.1, t * 0.15)) - 0.47) * 0.38;
    let warp2 = vec2f(fbm2(farAuv * 3.0 + vec2f(2.7, t * 0.09)) - 0.47, fbm2(farAuv * 3.0 + vec2f(7.3, t * 0.11)) - 0.47) * 0.25;
    let s1 = fbm((midAuv + warp1) * 2.5 + vec2f(sin(t * 0.24) * 0.16, t * 0.19));
    let s2 = fbm3((farAuv + warp2) * 4.2 + vec2f(-t * 0.08, t * 0.27)) * 1.0714;
    let riseFade = smoothstep(0.0, 0.88, worldUv.y) * (0.68 + 0.32 * smoothstep(0.18, 0.95, worldUv.y));
    let legacyDensity = smoothstep(0.36, 0.86, s1 * 0.62 + s2 * 0.38) * riseFade * 0.39;
    var density = legacyDensity;
    var smokeCol = mix(vec3f(0.40, 0.43, 0.48), vec3f(0.56, 0.59, 0.64), smoothstep(0.35, 0.82, s1));
    if (useD) {
      let zStart = max(0.3, strata.zFloor);
      let beer = 1.0 - exp(-1.90 * max(0.0, zTest - zStart) / max(2.5, dp.zP90 - zStart));
      let midPlume = exp(-abs(zTest - max(dp.subjectZ * 1.35, zStart + 0.8)) / max(1.5, dp.subjectZ)) * 0.36;
      let vol = smoothstep(0.26, 0.82, s1 * 0.60 + s2 * 0.40) * riseFade * clamp(beer + midPlume, 0.0, 1.0) * 0.54;
      density = mix(legacyDensity, vol, ds);
      let warmAnchorUv = select(dp.warmAnchor.xy, layerAnchor.xy, layerAnchor.z > 0.5);
      let warmStrength = select(dp.warmAnchor.w, 0.85, layerAnchor.z > 0.5);
      let warmScatter = invSmooth(0.0, 0.58, length((worldUv - warmAnchorUv) * vec2f(aspect, 1.0))) * warmStrength;
      let skyRim = invSmooth(0.0, 0.95, length((worldUv - dp.skyDir) * vec2f(aspect, 1.0))) * smoothstep(0.42, 0.82, s1 - s2 * 0.35 + 0.25);
      smokeCol = mix(smokeCol, vec3f(0.82, 0.58, 0.38), clamp(warmScatter * 0.58, 0.0, 0.58));
      smokeCol = mix(smokeCol, vec3f(0.72, 0.79, 0.88), clamp(skyRim * 0.28, 0.0, 0.28));
    }
    over = blendOver(over, smokeCol, density);
  } else if (atmo == 8u) { // 3-strata per-petal depth & SAM-occluded tumbling notched blossoms with 3D flip shading & DoF bokeh
    let pNearUv = pointerParticleWarp(uvNear, aspect, 0.036);
    let pMidUv = pointerParticleWarp(uvMid1, aspect, 0.020);
    let spdScale = 1.0 / sqrt(ps);
    var ptUvs = array<vec2f, 3>(uvFar + vec2f(0.63, 0.47), pMidUv, pNearUv + vec2f(0.37, 0.21));
    var ptCfg = array<vec4f, 3>(vec4f(12.0, 0.24, 0.30, 0.86), vec4f(8.0, 0.34, 0.42, 1.0), vec4f(5.2, 0.46, 0.56, 1.18));
    var ptBokeh = array<f32, 3>(bokehFar, bokehMid1, bokehNear);
    var ptGain = array<f32, 3>(0.82, 1.0, 1.0);
    var ptZMin = array<f32, 3>(zMid, zNear * 1.05, zNear * 0.78);
    var ptZMax = array<f32, 3>(zFar * 1.12, zMid, zNear * 1.20);
    for (var k: i32 = 0; k < 3; k++) {
      let c = ptCfg[k];
      let pt = petalLayerDepth(ptUvs[k], aspect, t, c.x * ps, c.y * spdScale, c.z * spdScale, c.w, ptBokeh[k], ptZMin[k], ptZMax[k], zTest, dp, useD);
      over = blendOver(over, pt.rgb, pt.a * ptGain[k]);
    }
  } else if (atmo == 9u) { // 3D world-space RGB-dispersed caustics + surface light shafts + rim-lit depth-occluded bubbles
    var causticUv = wAuv * 3.8;
    var causticWeight = invSmooth(0.05, 0.92, worldUv.y) * 0.28;
    if (useD) {
      let pos = unprojectPos(dTuv, zOcc, texSize, dp.fPxNorm);
      let nAo = sampleNormalAo(normalAoTex, dTuv);
      normalCached = nAo.xyz;
      aoCached = nAo.w;
      hasNormal = true;
      let upMask = mix(0.24, 1.0, clamp(-normalCached.y * 0.85 + 0.15, 0.0, 1.0));
      let shallowFade = exp(-max(0.0, zOcc - dp.zP10) / max(4.0, dp.zP90 * 0.9));
      let worldProj = vec2f(pos.x, pos.z * 0.65) * (1.8 / max(1.0, dp.zP50 * 0.35));
      causticUv = mix(causticUv, worldProj, ds * 0.55 * clamp(-normalCached.y * 0.7 + 0.3, 0.0, 1.0));
      causticWeight *= mix(1.0, upMask * (0.40 + 0.88 * shallowFade), ds);
      let absT = 1.0 - exp(-0.95 * max(0.0, zOcc - dp.zP10) / max(3.0, mix(dp.zP50, dp.zP90, 0.5)));
      over = blendOver(over, vec3f(0.03, 0.28, 0.44), absT * ds * 0.36);
    }
    let ridgeRgb = waterCausticRgb(causticUv, t);
    scr = addScreen(scr, ridgeRgb * vec3f(0.45, 0.92, 1.05), causticWeight);
    let shaftAngle = atan2(worldUv.y + 0.25, (worldUv.x - dp.skyDir.x) * aspect);
    let uwShafts = smoothstep(0.32, 0.72, fbm2(vec2f(shaftAngle * 6.5 + sin(t * 0.45) * 0.35, worldUv.y * 1.4 - t * 0.08)))
      * invSmooth(0.0, 0.82, worldUv.y) * select(0.11, mix(0.05, 0.16, smoothstep(zNear, zFar, zTest)), useD);
    scr = addScreen(scr, vec3f(0.42, 0.88, 1.0), uwShafts);
    let spdScale = 1.0 / sqrt(ps);
    var bUvs = array<vec2f, 3>(pointerParticleWarp(uvNear, aspect, 0.026), uvMid1 + vec2f(0.33, 0.27), uvMid + vec2f(0.61, 0.53));
    var bCfg = array<vec4f, 3>(vec4f(8.8, 0.56, 0.15, 0.68), vec4f(14.5, 0.42, 0.12, 0.48), vec4f(22.0, 0.30, 0.095, 0.30));
    var bBokeh = array<f32, 3>(bokehNear, bokehMid1, bokehMid);
    var bZMin = array<f32, 3>(zNear * 0.78, zNear * 1.05, zMid);
    var bZMax = array<f32, 3>(zNear * 1.22, zMid, zFar);
    var bubbleSum = 0.0;
    for (var k: i32 = 0; k < 3; k++) {
      let c = bCfg[k];
      bubbleSum += bubbleLayerDepth(bUvs[k], aspect, t, c.x * ps, c.y * spdScale, c.z, bBokeh[k], bZMin[k], bZMax[k], zTest, dp, useD) * c.w;
    }
    scr = addScreen(scr, vec3f(0.82, 0.97, 1.0), clamp(bubbleSum, 0.0, 0.86));
  } else if (atmo == 10u) { // 3-strata asynchronous bioluminescent fireflies with depth & SAM occlusion + gentle cursor boost
    var fUvs = array<vec2f, 3>(uvFar + vec2f(0.17, 0.67), uvMid1 + vec2f(0.43, 0.29), pointerParticleWarp(uvNear, aspect, 0.018));
    var fCfg = array<vec4f, 3>(vec4f(13.8, 0.095, 0.78, 0.72), vec4f(9.0, 0.125, 0.90, 0.92), vec4f(5.8, 0.155, 1.0, 1.0));
    var fBokeh = array<f32, 3>(bokehFar, bokehMid1, bokehNear);
    var fZMin = array<f32, 3>(zMid, zNear * 1.05, zNear * 0.80);
    var fZMax = array<f32, 3>(zFar * 1.15, zMid, zNear * 1.25);
    let ptrBoost = 1.0 + select(0.0, invSmooth(0.0, 0.28, length((screenUv - u.pointerParams.xy) * vec2f(aspect, 1.0))) * 0.45 * u.pointerParams.z, u.pointerParams.z > 0.01);
    for (var k: i32 = 0; k < 3; k++) {
      let c = fCfg[k];
      let fl = fireflyLayerDepth(fUvs[k], aspect, t * c.z, c.x * ps, c.y, fBokeh[k], fZMin[k], fZMax[k], zTest, dp, useD);
      scr = addScreen(scr, fl.rgb, clamp(fl.a * c.w * ptrBoost, 0.0, 0.96));
    }
  }
  }

  // --- Lighting & Framing Pass ---
  if (light > 0u) {
  let segShadowReady = hasSceneSeg && dInside > 0.5;
  let hasCustomCol = u.lightColorParams.w > 0.5;
  let customCol = u.lightColorParams.xyz;
  let hasStyle = u.lightStyleParams.w > 0.5;
  let styleLevel = i32(round(u.lightStyleParams.x));
  let styleMotion = i32(round(u.lightStyleParams.y));
  let shotProgress = u.lightStyleParams.z;
  // Shared dynamic light modulation & contrast scaling when light_level / light_motion are set on any lighting preset.
  let lvlKeyScale = selectLevel(styleLevel, 1.0, 0.68, 1.28, 1.48);
  let lvlShadeScale = selectLevel(styleLevel, 1.0, 0.45, 1.28, 0.62);
  let lvlReachScale = selectLevel(styleLevel, 1.0, 1.25, 0.76, 1.42);
  let styleDyn = select(vec4f(0.0, 0.0, 1.0, 0.0), evalLightDynamics(t, shotProgress, shotSeed, lightCueT, styleMotion), hasStyle);
  if (useD && !hasNormal && (light == 3u || light == 4u || light == 5u || light == 11u || light == 12u)) {
    let nAo = sampleNormalAo(normalAoTex, dTuv);
    normalCached = nAo.xyz;
    aoCached = nAo.w;
    hasNormal = true;
  }

  if (light == 1u) { // Sky-masked storm lightning + directional 3D bolt relighting + stark SAM/depth cast shadows
    let env = lightningEnvelope(t, shotSeed, lightCueT);
    let a = env.x * select(1.0, clamp(lvlKeyScale, 0.55, 1.55), hasStyle);
    let boltTint = select(vec3f(0.86, 0.93, 1.0), customCol * 1.04, hasCustomCol);
    if (a > 0.001) {
      let boltX = env.y;
      let autoSky = select(vec2f(boltX, 0.16), vec2f(mix(boltX, dp.skyDir.x, 0.45), dp.skyDir.y), useD);
      let skyAnchor = select(autoSky, layerAnchor.xy, layerAnchor.z > 0.5);
      let skyDist = length((worldUv - skyAnchor) * vec2f(aspect * 0.75, 1.0));
      let cloudMod = 0.72 + 0.38 * fbm3(wAuv * 3.2 + vec2f(shotSeed * 1.7, 0.0));
      var lightA = clamp(a + invSmooth(0.0, 1.15, skyDist) * a * 0.85 * cloudMod, 0.0, 0.62);
      if (useD && a > 0.002) {
        let pos = unprojectPos(dTuv, zOcc, texSize, dp.fPxNorm);
        if (!hasNormal) {
          let nAo = sampleNormalAo(normalAoTex, dTuv);
          normalCached = nAo.xyz;
          aoCached = nAo.w;
          hasNormal = true;
        }
        let n = normalCached;
        let boltTexUv = containUv(skyAnchor, res, texSize).xy;
        let boltZ = max(dp.zP90, dp.subjectZ * 2.2);
        let boltPos = unprojectPos(boltTexUv, boltZ, texSize, dp.fPxNorm);
        let lDir = normalize(boltPos - pos);
        let dirLit = max(0.0, dot(n, lDir));
        let fresnel = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.4);
        let boltReach = max(dp.zP50 * 1.8, 6.0);
        let boltShadow = select(
          1.0,
          sampleSoftShadow(depthTex, pos, n, lDir * boltReach, texSize, dp, ign, segShadowReady, false),
          skyEff < 0.94
        );
        let castDark = (1.0 - boltShadow) * (1.0 - skyEff) * clamp(a * 2.6, 0.0, 1.0);
        ambient *= mix(vec3f(1.0), vec3f(0.45, 0.50, 0.62), clamp(castDark * ds * 0.68 * lvlShadeScale, 0.0, 0.88));
        let viewDir = normalize(-pos);
        let wetSpec = select(0.0, pow(max(0.0, dot(n, normalize(lDir + viewDir))), 42.0) * wetGloss * boltShadow * a * 1.15, wetGloss > 0.01);
        let topRim = clamp(-n.y, 0.0, 1.0) * 0.55 + fresnel * 0.55 + dirLit * 0.65;
        let skyBoost = mix(0.32, 1.35, max(skyEff, smoothstep(dp.subjectZ, max(dp.zP90, dp.subjectZ + 0.001), zOcc)));
        relight += boltTint * (a * (0.35 + 1.25 * dirLit * boltShadow + 0.65 * fresnel) * ds);
        lightA = clamp(lightA * mix(1.0, (skyBoost + topRim * 0.35) * (0.35 + 0.65 * boltShadow), ds) + wetSpec, 0.0, 0.78);
      }
      scr = addScreen(scr, boltTint, lightA);
    }
  } else if (light == 2u) { // Flash: inverse-square camera strobe exposure boost + clean highlight bloom
    let pulse = pow(max(0.0, 1.0 - cueT / 0.45), 1.35) * select(1.0, clamp(lvlKeyScale, 0.6, 1.45), hasStyle);
    let flashTint = select(vec3f(0.96, 0.97, 1.0), customCol * 1.06, hasCustomCol);
    let baseA = pulse * 0.35;
    var falloff = 1.0;
    if (useD && baseA > 0.001) {
      let refZ = max(0.5, dp.subjectZ);
      let ratio = refZ / max(0.4, zOcc);
      if (!hasNormal) {
        let nAo = sampleNormalAo(normalAoTex, dTuv);
        normalCached = nAo.xyz;
        aoCached = nAo.w;
        hasNormal = true;
      }
      let n = normalCached;
      let frontFacing = 0.60 + 0.40 * clamp(-n.z, 0.0, 1.0);
      falloff = mix(1.0, clamp((0.28 + 0.92 * ratio * ratio) * frontFacing, 0.22, 1.55), ds);
      relight += flashTint * (pulse * 0.72 * falloff * ds);
    }
    scr = addScreen(scr, flashTint, clamp(baseA * falloff * 0.85, 0.0, 0.54));
  } else if (light == 3u || light == 5u) { // warm_glow / flicker: cinema albedo relighting + true SAM/depth cast shadows + self-shadow modeling
    let isFlicker = light == 5u;
    let flameWave = 0.50 + 0.24 * sin(t * 6.7) + 0.16 * sin(t * 11.3 + 1.4) + 0.10 * sin(t * 19.1 + 0.5);
    let rawBaseAmp = select(0.115 + sin(t * 0.75) * 0.028, 0.045 + flameWave * 0.09, isFlicker);
    let baseAmp = rawBaseAmp * select(1.0, styleDyn.z * lvlKeyScale, hasStyle);
    let legacyCenter = select(
      vec2f(0.5 + sin(t * 0.22) * 0.05, 0.42 + cos(t * 0.18) * 0.035),
      vec2f(0.5 + sin(t * 5.3) * 0.018, 0.62 + cos(t * 7.1) * 0.01),
      isFlicker
    );
    let hasCustomAnchor = layerAnchor.z > 0.5;
    var center = select(legacyCenter, layerAnchor.xy, hasCustomAnchor);
    if (hasStyle) {
      center = clamp(center + styleDyn.xy, vec2f(0.04), vec2f(0.96));
    }
    let haloDist = length((worldUv - center) * vec2f(aspect, 1.0));
    var haloContrib = invSmooth(0.0, select(0.90, 0.82, isFlicker), haloDist) * baseAmp * select(1.25, 1.35, isFlicker);
    var specContrib = 0.0;
    let defaultWarm = select(
      vec3f(1.0, 0.76, 0.44),
      mix(vec3f(1.0, 0.48, 0.16), vec3f(1.0, 0.82, 0.44), clamp(flameWave, 0.0, 1.0)),
      isFlicker
    );
    let warmTint = select(defaultWarm, customCol * 1.06, hasCustomCol);
    if (useD) {
      if (!hasCustomAnchor) {
        center = clamp(mix(legacyCenter, dp.warmAnchor.xy, dp.warmAnchor.w * ds) + select(vec2f(0.0), styleDyn.xy, hasStyle), vec2f(0.04), vec2f(0.96));
      }
      let pos = unprojectPos(dTuv, zOcc, texSize, dp.fPxNorm);
      let normal = normalCached;
      let ao = aoCached;
      let lightTexUv = containUv(center, res, texSize).xy;
      let anchorZ = select(
        dp.warmAnchor.z,
        select(decodeDepthFast(depthTex, lightTexUv, dp).x, layerAnchor.w, layerAnchor.w > 0.05),
        hasCustomAnchor
      );
      let lightZ = max(0.24, anchorZ - select(0.16, 0.24, hasCustomAnchor) - select(0.0, anchorZ * styleDyn.w, hasStyle));
      let lightPos = unprojectPos(lightTexUv, lightZ, texSize, dp.fPxNorm);
      let pl = evalPointLight3D(
        depthTex, pos, normal, lightPos, texSize, dp, ign, segShadowReady, skyEff,
        max(2.1, dp.zP50 * 0.85 * lvlReachScale), 0.30, mix(20.0, 44.0, wetGloss), mix(0.30, 0.78, wetGloss)
      );
      let anchorWeight = select(dp.warmAnchor.w, 0.95, hasCustomAnchor);
      let keyEnergy = (0.16 + 0.84 * pl.wrapNdotL) * pl.falloff * pl.shadow * ao * baseAmp * (2.7 + 1.4 * anchorWeight) * 1.15;
      relight += warmTint * ((keyEnergy + pl.rim * baseAmp * 1.60) * ds);
      // Real cast shadows behind SAM/depth occluders + sculptural attached self-shadowing in cool shadow fill.
      let castShadow = (1.0 - pl.shadow) * smoothstep(0.02, 0.30, pl.falloff + 0.16) * (1.0 - skyEff);
      let selfShadow = (1.0 - pl.wrapNdotL) * smoothstep(0.08, 0.65, pl.falloff) * 0.34;
      let shadeAmt = clamp((castShadow * 0.72 + selfShadow * (0.45 + 0.55 * pl.shadow) + (1.0 - ao) * 0.60) * lvlShadeScale, 0.0, 0.84);
      let coolFill = mix(vec3f(0.94, 0.96, 0.99), vec3f(1.0), clamp(pl.falloff * 1.45 + 0.12, 0.0, 1.0));
      let shadowMul = mix(vec3f(1.0), vec3f(0.22, 0.27, 0.40), shadeAmt * (0.55 + 0.45 * anchorWeight));
      ambient *= mix(vec3f(1.0), coolFill * shadowMul, clamp(ds * 0.76 * lvlShadeScale, 0.0, 0.88));
      let nearHalo = invSmooth(0.0, 0.56, length((worldUv - center) * vec2f(aspect, 1.0))) * baseAmp * (0.95 + 0.65 * anchorWeight);
      let bounceGlow = (0.20 + 0.80 * pl.ndotl) * pl.falloff * pl.shadow * baseAmp * 0.92;
      haloContrib = mix(haloContrib, clamp(nearHalo * 0.52 * (0.28 + 0.72 * pl.shadow) + bounceGlow * 0.75, 0.0, 0.40), ds);
      specContrib = pl.spec * pl.falloff * pl.shadow * baseAmp * 1.45 * ds;
    }
    scr = addScreen(scr, warmTint, haloContrib);
    if (specContrib > 0.002) {
      scr = addScreen(scr, mix(warmTint, vec3f(1.0), 0.45), clamp(specContrib, 0.0, 0.28));
    }
  } else if (light == 4u) { // cold_tint: nocturnal moonlight + directional silver rim + soft SAM/depth moon shadows
    let pulse = (0.058 + sin(t * 0.45) * 0.012) * select(1.0, styleDyn.z * lvlKeyScale, hasStyle);
    let edge = smoothstep(0.15, 1.05, length(screenUv - vec2f(0.5, 0.4)));
    var strength = select(mix(0.35, 1.0, edge) * 1.25, edge * 0.55, hasBaseTex);
    let moonKeyCol = select(vec3f(0.55, 0.76, 1.05), customCol * 1.05, hasCustomCol);
    let moonRimCol = select(vec3f(0.68, 0.84, 1.0), mix(customCol, vec3f(1.0), 0.35), hasCustomCol);
    let moonWashCol = select(vec3f(0.18, 0.36, 0.68), customCol * 0.62, hasCustomCol);
    if (useD) {
      let farGain = mix(0.75, 1.55, smoothstep(dp.subjectZ * 0.8, max(dp.zP90, dp.subjectZ * 0.8 + 0.001), zOcc));
      strength *= mix(1.0, farGain, ds * 0.62);
      let pos = unprojectPos(dTuv, zOcc, texSize, dp.fPxNorm);
      let n = normalCached;
      let hasCustomAnchor = layerAnchor.z > 0.5;
      let srcUv = clamp(select(dp.skyDir, layerAnchor.xy, hasCustomAnchor) + select(vec2f(0.0), styleDyn.xy, hasStyle), vec2f(0.02), vec2f(0.98));
      let skyDirVec = normalize(vec3f((srcUv.x - 0.5) * 1.6, -(0.62 - srcUv.y), -0.45));
      let moonDiff = max(0.0, dot(n, skyDirVec));
      let moonReach = min(max(dp.zP50 * 1.15 * lvlReachScale, 4.5), 10.0);
      let moonShadow = select(
        1.0,
        sampleSoftShadow(depthTex, pos, n, skyDirVec * moonReach, texSize, dp, ign, segShadowReady, false),
        skyEff < 0.94
      );
      let moonCast = (1.0 - moonShadow) * (1.0 - skyEff);
      let moonRim = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.3) * clamp(-n.y * 0.65 + 0.45, 0.0, 1.0) * (0.35 + 0.65 * moonShadow);
      let viewDir = normalize(-pos);
      let moonWetSpec = select(0.0, pow(max(0.0, dot(n, normalize(skyDirVec + viewDir))), 42.0) * wetGloss * moonShadow * 0.34, wetGloss > 0.01);
      let moonShade = mix(vec3f(0.92, 0.95, 1.0), vec3f(0.60, 0.68, 0.84), clamp((moonCast * 0.62 + (1.0 - moonDiff) * 0.16) * lvlShadeScale, 0.0, 0.78));
      ambient *= mix(vec3f(1.0), moonShade, clamp(ds * 0.40 * lvlShadeScale, 0.0, 0.78));
      relight += moonKeyCol * ((moonDiff * moonShadow * 0.24 + moonRim * 0.32) * select(1.0, styleDyn.z * lvlKeyScale, hasStyle) * ds);
      scr = addScreen(scr, moonRimCol, clamp((moonRim * 0.15 + moonWetSpec) * select(1.0, styleDyn.z, hasStyle) * ds, 0.0, 0.30));
    }
    over = blendOver(over, moonWashCol, clamp(strength * pulse, 0.0, 0.24));
  } else if (light == 6u) { // vignette: smooth cinema anamorphic lens falloff
    let d = length((screenUv - 0.5) * vec2f(1.12, 1.0));
    let vig = pow(smoothstep(0.30, 0.88, d), 1.35) * 0.52;
    ambient *= mix(vec3f(1.0), vec3f(0.42, 0.44, 0.50), vig);
    over = blendOver(over, vec3f(0.0), vig * 0.42);
  } else if (light == 7u && !hasBaseTex) { // film_grain overlay fallback
    let frame = floor(t * 24.0);
    let g = hash21(floor(screenUv * res * 0.5) + vec2f(frame * 13.7, frame * 7.3)) - 0.5;
    let grainRgb = select(vec3f(0.0), vec3f(1.0), g > 0.0);
    over = blendOver(over, grainRgb, abs(g) * 0.14);
  } else if (light == 8u) { // dream_bloom: Pro-Mist film halation stronger in distant depth planes
    let pulse = (0.11 + sin(t * 0.52) * 0.025) * select(1.0, styleDyn.z * lvlKeyScale, hasStyle);
    let dreamCol = select(vec3f(1.0, 0.90, 0.95), customCol * 1.04, hasCustomCol);
    let c1 = vec2f(0.5 + sin(t * 0.22) * 0.04, 0.44 + cos(t * 0.18) * 0.03) + select(vec2f(0.0), styleDyn.xy * 0.5, hasStyle);
    let softVeil = invSmooth(0.0, 1.05, length((worldUv - c1) * vec2f(aspect * 0.78, 1.0)));
    let edgeHalation = smoothstep(0.32, 0.95, length(screenUv - vec2f(0.5))) * 0.42;
    var dream = clamp((softVeil * 0.85 + edgeHalation) * pulse, 0.0, 0.34);
    if (useD) {
      let bgMask = smoothstep(dp.subjectZ * 0.88, max(dp.zP90, dp.subjectZ * 0.92 + 0.001), zScene);
      let bgBloom = mix(0.45, 1.42, bgMask);
      dream = clamp(dream * mix(1.0, bgBloom, ds * 0.82), 0.0, 0.42);
      relight += dreamCol * (bgMask * pulse * 0.38 * ds);
    }
    scr = addScreen(scr, dreamCol, dream);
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
    let swayX = clamp(select(autoX, layerAnchor.x + sin(t * 0.26) * 0.012, hasCustomAnchor) + select(vec2f(0.0), styleDyn.xy, hasStyle).x, 0.04, 0.96);
    let targetY = clamp(select(select(0.54, dp.subjectUv.y + 0.05, useD), layerAnchor.y, hasCustomAnchor) + select(vec2f(0.0), styleDyn.xy, hasStyle).y, 0.08, 0.94);
    let spotTint = select(vec3f(1.04, 0.94, 0.76), customCol * 1.08, hasCustomCol);
    let coneHalfWidth = mix(0.09, 0.40, clamp(worldUv.y, 0.0, 1.0)) * mix(1.0, lvlReachScale, 0.45);
    let dx = abs(worldUv.x - swayX) / max(0.05, coneHalfWidth);
    let beam = invSmooth(0.28, 1.15, dx) * invSmooth(0.0, 1.15, worldUv.y * 0.72);
    let stagePool = invSmooth(0.0, 0.48 * mix(1.0, lvlReachScale, 0.45), length((worldUv - vec2f(swayX, targetY)) * vec2f(aspect * 0.75, 1.15)));
    var lit = clamp(max(beam * 0.82, stagePool) * select(1.0, styleDyn.z, hasStyle), 0.0, 1.0);
    var volDust = 0.0;
    var rimCatch = 0.0;
    if (useD && (lit > 0.01 || beam > 0.01)) {
      let targetZ = select(dp.subjectZ, select(dp.subjectZ, layerAnchor.w, layerAnchor.w > 0.05), hasCustomAnchor);
      let zPool = exp(-abs(zScene - targetZ) / max(1.5, targetZ * 1.08 * lvlReachScale));
      if (!hasNormal) {
        let nAo = sampleNormalAo(normalAoTex, dTuv);
        normalCached = nAo.xyz;
        aoCached = nAo.w;
        hasNormal = true;
      }
      let pos = unprojectPos(dTuv, zOcc, texSize, dp.fPxNorm);
      let n = normalCached;
      let topCatch = 0.65 + 0.35 * clamp(-n.y * 0.70 - n.z * 0.50, 0.0, 1.0);
      let spotTexUv = containUv(vec2f(swayX, 0.04), res, texSize).xy;
      let spotPos = unprojectPos(spotTexUv, max(0.35, targetZ * 0.88), texSize, dp.fPxNorm);
      let spotToLight = spotPos - pos;
      let spotShadow = select(
        1.0,
        mix(1.0, sampleSoftShadow(depthTex, pos, n, spotToLight, texSize, dp, ign, segShadowReady, true), 0.86 * ds),
        lit > 0.01 && skyEff < 0.94
      );
      let spotWetSpec = select(0.0, pow(max(0.0, dot(n, normalize(normalize(spotToLight) + normalize(-pos)))), 42.0) * wetGloss * lit * spotShadow * 0.28, wetGloss > 0.01);
      rimCatch = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.2) * clamp(-n.y + 0.35, 0.0, 1.0) * zPool * lit * spotShadow + spotWetSpec;
      lit *= mix(1.0, (0.28 + 0.72 * zPool) * topCatch * spotShadow, ds * 0.90);
      if (beam > 0.01) {
        let coneVis = particleVis(zScene, targetZ * 0.92, dp);
        let hazeNoise = 0.72 + 0.28 * fbm2(wAuv * 3.0 + vec2f(0.0, -t * 0.07));
        let uvMidSpot = planeParallaxUv(worldUv, cam, max(dp.subjectZ * 1.12, dp.zP50 * 0.92), dp, camOrbit);
        let dustMotes = particleDotsDepth(uvMidSpot, aspect, t * 0.75, 13.5, 0.0, -0.05, 0.45, 0.07, 2.1, 0.42, 0.28, 1.0, dp.zP10, dp.zP90, zScene, dp, false).x;
        volDust = beam * coneVis * (hazeNoise * 0.11 + dustMotes * 0.16) * ds;
      }
      relight += spotTint * ((lit * 0.40 + rimCatch * 0.48) * lvlKeyScale * ds);
    }
    let shade = 1.0 - lit;
    ambient *= mix(vec3f(1.0), vec3f(0.36, 0.40, 0.50), clamp(shade * 0.82 * lvlShadeScale, 0.0, 0.92));
    over = blendOver(over, vec3f(0.015, 0.022, 0.042), clamp(shade * 0.24 * lvlShadeScale, 0.0, 0.45));
    scr = addScreen(scr, mix(spotTint, vec3f(1.0), 0.25), clamp((lit * 0.10 + volDust + rimCatch * 0.14) * lvlKeyScale, 0.0, 0.42));
  } else if (light == 11u) { // light_3d: cinema 3D point/directional light with SAM+depth shadows, selectable color, level & dynamic motion
    let motionId = select(1, styleMotion, hasStyle);
    let dyn = evalLightDynamics(t, shotProgress, shotSeed, lightCueT, motionId);
    let energy = max(0.04, dyn.z);
    let hasCustomAnchor = layerAnchor.z > 0.5;
    let autoAnchor = select(vec2f(0.5, 0.44), mix(dp.subjectUv, dp.warmAnchor.xy, clamp(dp.warmAnchor.w, 0.15, 1.0)), useD);
    let baseCenter = select(autoAnchor, layerAnchor.xy, hasCustomAnchor);
    let center = clamp(baseCenter + dyn.xy, vec2f(0.03), vec2f(0.97));
    let keyCol = select(vec3f(1.08, 0.90, 0.68), customCol * 1.12, hasCustomCol);
    let specTint = mix(keyCol, vec3f(1.0), 0.46);
    let dist2D = length((worldUv - center) * vec2f(aspect, 1.0));

    // Level presets: 0=balanced (manual 3D light match), 1=subtle, 2=dramatic (chiaroscuro), 3=bright (blazing beacon).
    let keyGain = selectLevel(styleLevel, 1.10, 0.65, 1.42, 1.60);
    let specGain = selectLevel(styleLevel, 0.42, 0.24, 0.62, 0.78);
    let ambAmt = selectLevel(styleLevel, 0.44, 0.18, 0.70, 0.24);
    let shadeCap = selectLevel(styleLevel, 0.64, 0.36, 0.78, 0.44);
    let reachMul = selectLevel(styleLevel, 0.76, 1.15, 0.58, 1.38);
    let coreAmt = selectLevel(styleLevel, 0.14, 0.08, 0.16, 0.26);

    if (useD) {
      let pos = unprojectPos(dTuv, zOcc, texSize, dp.fPxNorm);
      let normal = normalCached;
      let ao = aoCached;
      let lightTexUv = containUv(center, res, texSize).xy;
      let sampledAnchorZ = decodeDepthFast(depthTex, lightTexUv, dp).x;
      let rawAnchorZ = select(
        select(dp.warmAnchor.z, sampledAnchorZ, dp.warmAnchor.w < 0.35),
        select(sampledAnchorZ, layerAnchor.w, layerAnchor.w > 0.05),
        hasCustomAnchor
      );
      let pullFrac = clamp(0.18 + dyn.w, 0.06, 0.36);
      let lightZ = max(0.28, rawAnchorZ - max(0.26, rawAnchorZ * pullFrac));
      let lightPos = unprojectPos(lightTexUv, lightZ, texSize, dp.fPxNorm);
      let pl = evalPointLight3D(
        depthTex, pos, normal, lightPos, texSize, dp, ign, segShadowReady, skyEff,
        max(1.5, dp.zP50 * 0.68 * reachMul), 0.20, mix(22.0, 44.0, wetGloss), mix(specGain, specGain * 1.75, wetGloss)
      );

      let castShadow = (1.0 - pl.shadow) * smoothstep(0.01, 0.24, pl.falloff + 0.14) * (1.0 - skyEff);
      let attachedShadow = (1.0 - pl.wrapNdotL) * smoothstep(0.06, 0.70, pl.falloff) * 0.44;
      let totalShade = clamp(castShadow * 0.78 + attachedShadow * (0.45 + 0.55 * pl.shadow) + (1.0 - ao) * 0.70, 0.0, shadeCap);

      let warmBias = clamp(keyCol.r - keyCol.b, -0.6, 0.6) * 0.5 + 0.5;
      let isLocalEmitter = u.layerParams.y > 3.5;
      let baseFarFill = mix(vec3f(0.80, 0.84, 0.92), vec3f(0.85, 0.88, 0.94), warmBias);
      let farFillCol = select(baseFarFill, vec3f(0.95, 0.96, 0.98), isLocalEmitter);
      let deepShadowCol = mix(vec3f(0.32, 0.38, 0.50), vec3f(0.38, 0.42, 0.52), warmBias);
      let farAmbient = mix(farFillCol, vec3f(1.0), clamp(pl.falloff * 1.35 * min(1.2, energy), 0.0, 1.0));
      let shadowTint = mix(vec3f(1.0), deepShadowCol, totalShade);
      ambient *= mix(vec3f(1.0), farAmbient * shadowTint, clamp(ambAmt * ds, 0.0, 0.86));

      let irradiance = (0.14 + 0.86 * pl.ndotl) * pl.falloff * pl.shadow * ao * energy;
      let rimLight = pl.rim * energy;
      relight += keyCol * ((irradiance * keyGain + rimLight * (keyGain * 0.42)) * ds);
      let floorLift = irradiance * 0.075 * keyGain * ds;
      let specAmt = pl.spec * pl.falloff * pl.shadow * energy * ds;
      let coreGlow = invSmooth(0.0, 0.18 * mix(1.0, reachMul, 0.4), dist2D) * coreAmt * energy * (0.25 + 0.75 * pl.shadow);
      scr = addScreen(scr, keyCol, clamp(floorLift + coreGlow, 0.0, 0.42));
      if (specAmt > 0.002) {
        scr = addScreen(scr, specTint, clamp(specAmt, 0.0, 0.38));
      }
    } else {
      let fallbackGlow = invSmooth(0.0, 0.46 * reachMul, dist2D) * (0.24 * keyGain * energy);
      scr = addScreen(scr, keyCol, clamp(fallbackGlow, 0.0, 0.45));
    }
  } else if (light == 12u) { // env_light: overhead 3D sky & day/night directional environment light with hemisphere shading, cast shadows & cloud drift
    let motionId = select(0, styleMotion, hasStyle);
    let hasCustomAnchor = layerAnchor.z > 0.5;
    let baseSkyUv = select(
      select(vec2f(0.42, 0.08), vec2f(dp.skyDir.x, min(dp.skyDir.y, 0.24)), useD),
      vec2f(layerAnchor.x, min(layerAnchor.y, 0.58)),
      hasCustomAnchor
    );
    let dyn = evalLightDynamics(t, shotProgress, shotSeed, lightCueT, motionId);
    let pCycle = select(fract(t * 0.18), clamp(shotProgress, 0.0, 1.0), shotProgress >= 0.0);

    // Resolve time-of-day color & nocturnal exposure factor (supports static day/golden/dusk/night colors AND live day_to_night / night_to_day transitions).
    var envCol = select(vec3f(1.0, 0.96, 0.90), customCol, hasCustomCol);
    var nightAmt = clamp((0.68 - dot(envCol, vec3f(0.36, 0.50, 0.14))) * 1.45 + max(0.0, envCol.b - envCol.r) * 0.65, 0.0, 1.0);
    var sunUv = clamp(baseSkyUv + dyn.xy, vec2f(0.04, 0.02), vec2f(0.96, 0.68));
    var energy = max(0.10, dyn.z);

    if (motionId == 10 || motionId == 11) {
      // Smooth celestial progression: day <-> golden hour <-> twilight dusk <-> deep moonlit night.
      let phase = select(1.0 - pCycle, pCycle, motionId == 10); // 0 = bright day, 1 = deep night
      let dayC = vec3f(1.0, 0.96, 0.89);
      let goldenC = vec3f(1.0, 0.64, 0.30);
      let duskC = vec3f(0.46, 0.52, 0.86);
      let nightC = vec3f(0.30, 0.46, 0.78);
      let cDayGold = mix(dayC, goldenC, smoothstep(0.08, 0.46, phase));
      let cGoldDusk = mix(cDayGold, duskC, smoothstep(0.42, 0.74, phase));
      let cycleCol = mix(cGoldDusk, nightC, smoothstep(0.68, 0.96, phase));
      envCol = select(cycleCol, mix(cycleCol, customCol, 0.35), hasCustomCol);
      nightAmt = smoothstep(0.38, 0.92, phase);
      let arcX = select(mix(0.14, 0.82, pCycle), mix(0.18, 0.86, pCycle), motionId == 10);
      let elevY = select(mix(0.44, 0.06, smoothstep(0.0, 0.82, pCycle)), mix(0.06, 0.46, smoothstep(0.14, 1.0, pCycle)), motionId == 10);
      sunUv = vec2f(arcX, elevY);
      energy = mix(1.16, 0.54, nightAmt);
    } else if (motionId == 3) {
      // Celestial sweep: sun/moon arcs across the upper sky dome, rotating 3D shadows smoothly.
      let sweepU = select(0.5 - 0.5 * cos(t * 0.72 + shotSeed), 0.5 - 0.5 * cos(3.14159265 * clamp(shotProgress, 0.0, 1.0)), shotProgress >= 0.0);
      sunUv = vec2f(mix(0.10, 0.90, sweepU), clamp(baseSkyUv.y + 0.16 * (1.0 - sin(3.14159265 * sweepU)), 0.03, 0.45));
      energy = 0.88 + 0.24 * sin(3.14159265 * sweepU);
    }

    // Level presets: 0=balanced, 1=subtle, 2=dramatic (deep night/low-sun chiaroscuro), 3=bright (blazing high sun / luminous sky).
    let keyGain = selectLevel(styleLevel, 0.82, 0.46, 1.08, 1.32);
    let shadowDepth = selectLevel(styleLevel, 0.46, 0.24, 0.72, 0.32);
    let ambContrast = selectLevel(styleLevel, 0.44, 0.22, 0.72, 0.28);
    let specGain = selectLevel(styleLevel, 0.34, 0.18, 0.48, 0.66);

    // Optional drifting volumetric cloud shadow canopy (motionId == 9 "clouds" or 8 "storm").
    var cloudVis = 1.0;
    if (motionId == 9 || motionId == 8) {
      let cSpeed = select(0.16, 0.30, motionId == 8);
      let cUv = wAuv * 2.1 + vec2f(-t * cSpeed, t * cSpeed * 0.32) + vec2f(shotSeed * 1.9, 0.0);
      let cNoise = fbm3(cUv);
      cloudVis = mix(select(0.24, 0.14, motionId == 8), 1.15, smoothstep(0.34, 0.68, cNoise));
    }

    let skyDomeCol = mix(envCol * 0.92 + vec3f(0.06, 0.08, 0.12), vec3f(0.09, 0.15, 0.29), nightAmt * 0.78);
    let isTimeShift = motionId == 10 || motionId == 11;
    let nightExpMin = select(selectLevel(styleLevel, 0.76, 0.88, 0.52, 0.90), 0.42, isTimeShift);
    let nightExposure = mix(1.04, nightExpMin, nightAmt);
    let groundBounceCol = mix(
      mix(vec3f(0.76, 0.76, 0.80), envCol * 0.72 + vec3f(0.28), 0.50),
      vec3f(0.46, 0.54, 0.68),
      nightAmt
    );

    if (useD) {
      let pos = unprojectPos(dTuv, zOcc, texSize, dp.fPxNorm);
      let n = normalCached;
      let ao = aoCached;
      // Overhead directional sun/moon vector pointing from top hemisphere toward the scene.
      let envDir = normalize(vec3f((sunUv.x - 0.5) * 2.15, -(0.92 - sunUv.y * 0.95), -0.46));
      let ndotl = max(0.0, dot(n, envDir));
      let wrapSun = clamp((dot(n, envDir) + 0.22) / 1.22, 0.0, 1.0);
      let upHemisphere = clamp(-n.y * 0.65 + 0.35, 0.0, 1.0);
      let shadowReach = min(max(dp.zP50 * 1.15, 4.5), 10.0);
      let castShadow = select(
        1.0,
        sampleSoftShadow(depthTex, pos, n, envDir * shadowReach, texSize, dp, ign, segShadowReady, false),
        skyEff < 0.94
      );
      let effectiveSun = castShadow * cloudVis;
      let inShadow = clamp((1.0 - effectiveSun) * (1.0 - skyEff) * 0.78 + (1.0 - wrapSun) * 0.34 + (1.0 - ao) * 0.48, 0.0, 0.90);

      // Hemisphere ambient + time-of-day exposure + directional cast shadow darkening.
      let hemiTint = mix(groundBounceCol, mix(vec3f(1.0), envCol * 0.95 + vec3f(0.12), 0.55), upHemisphere);
      let shadowMul = mix(vec3f(1.0), mix(vec3f(0.52, 0.56, 0.66), vec3f(0.40, 0.47, 0.62), nightAmt), inShadow * shadowDepth);
      let envAmbient = hemiTint * shadowMul * mix(1.0, nightExposure, ambContrast * 0.92);
      // Sky pixels shift cleanly toward time-of-day sky dome rather than receiving ground cast shadows.
      let skyGrade = mix(vec3f(1.0), mix(envCol * 0.96 + vec3f(0.12), vec3f(0.52, 0.62, 0.82), nightAmt), clamp(ambContrast * 0.55, 0.0, 0.65));
      ambient *= mix(mix(vec3f(1.0), envAmbient, clamp(ambContrast * ds, 0.0, 0.88)), skyGrade, skyEff);

      // Overhead directional sun/moon relight + top-sky rim + wet/dry specular sheen.
      let viewDir = normalize(-pos);
      let halfVec = normalize(envDir + viewDir);
      let spec = pow(max(0.0, dot(n, halfVec)), mix(24.0, 48.0, wetGloss)) * mix(specGain, specGain * 1.75, wetGloss);
      let topRim = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.2) * upHemisphere * (0.30 + 0.70 * effectiveSun);
      let directKey = (0.12 + 0.88 * ndotl) * effectiveSun * ao * energy * (1.0 - skyEff * 0.75);
      let skyTopFill = upHemisphere * ao * energy * mix(0.22, 0.30, nightAmt) * (0.45 + 0.55 * cloudVis);
      relight += envCol * ((directKey * keyGain + skyTopFill * keyGain * 0.65 + topRim * keyGain * 0.42) * ds);

      // Subtle overhead horizon/sky glow & aerial perspective at far depths.
      let farFactor = smoothstep(dp.subjectZ * 0.9, max(dp.zP90, dp.subjectZ + 1.0), zOcc);
      let topGrad = invSmooth(0.0, 0.78, worldUv.y) * (0.14 + 0.22 * skyEff + 0.14 * farFactor);
      let sunHalo = invSmooth(0.0, 0.55, length((worldUv - sunUv) * vec2f(aspect * 0.85, 1.0))) * (0.14 * energy * cloudVis) * (0.35 + 0.65 * max(skyEff, farFactor));
      let specAmt = spec * effectiveSun * energy * ds * (1.0 - skyEff);
      let nightVeil = clamp((farFactor * 0.10 + skyEff * 0.12) * nightAmt * ambContrast, 0.0, 0.14);
      if (nightVeil > 0.002) {
        over = blendOver(over, skyDomeCol, nightVeil);
      }
      scr = addScreen(scr, envCol, clamp((topGrad * 0.45 * energy * (1.0 - nightAmt * 0.55) + sunHalo) * keyGain * 0.65, 0.0, 0.36));
      if (specAmt > 0.002) {
        scr = addScreen(scr, mix(envCol, vec3f(1.0), 0.45), clamp(specAmt, 0.0, 0.34));
      }
    } else {
      let topWash = invSmooth(0.0, 0.88, worldUv.y);
      let gradExposure = mix(1.0, nightExposure, ambContrast * 0.75);
      ambient *= mix(vec3f(1.0), mix(groundBounceCol, envCol, topWash * 0.55) * gradExposure, ambContrast * 0.82);
      scr = addScreen(scr, envCol, clamp(topWash * 0.22 * keyGain * energy * cloudVis * (1.0 - nightAmt * 0.45), 0.0, 0.38));
    }
  }
  }

  return LayerOut(vec4f(over.rgb, clamp(over.a, 0.0, 1.0)), scr, relight, ambient);
}

fn applyLayerToBase(base: vec4f, lo: LayerOut, weight: f32, origRgb: vec3f, baseIsLinear: bool) -> vec4f {
  let w = clamp(weight, 0.0, 1.0);
  let hdrMode = u.qualityParams.x > 0.5;
  let origLuma = dot(origRgb, vec3f(0.299, 0.587, 0.114));
  let curRgbApprox = select(base.rgb, linearToSrgb(min(max(base.rgb, vec3f(0.0)), vec3f(1.0))), baseIsLinear);
  let curLuma = dot(curRgbApprox, vec3f(0.299, 0.587, 0.114));
  // Protect bright artwork highlights & painted practical lights from ambient/dark-veil crushing.
  let hiProtect = smoothstep(0.60, 0.94, origLuma);
  let effAmb = mix(lo.ambient, vec3f(1.0), hiProtect * 0.72);
  // Prevent serial lighting passes from compounding ambient darkening on top of already-darkened pixels.
  let priorRatio = clamp(curLuma / max(0.02, origLuma), 0.0, 1.0);
  let compoundDamp = mix(0.24, 1.0, smoothstep(0.48, 0.92, priorRatio));
  let finalAmb = mix(vec3f(1.0), effAmb, w * compoundDamp);

  let baseLin = select(srgbToLinear(base.rgb), max(base.rgb, vec3f(0.0)), baseIsLinear);
  let origLin = srgbToLinear(origRgb);
  var lin = baseLin * finalAmb;

  let albedoRef = max(baseLin, origLin * 0.72);
  let albedoFloor = vec3f(select(0.014, 0.0025, hdrMode)) * smoothstep(0.006, 0.055, max(origRgb.r, max(origRgb.g, origRgb.b)));
  let litBoost = (albedoRef + albedoFloor) * lo.relight * w;
  if (hdrMode) {
    lin += litBoost;
  } else if (max(litBoost.r, max(litBoost.g, litBoost.b)) > 0.0005) {
    lin = max(lin, softClipKnee(lin + litBoost, 0.86));
  }

  let overA = clamp(lo.over.a * w, 0.0, 1.0);
  var overCol = vec3f(0.0);
  var effOverA = 0.0;
  if (overA > 0.0005) {
    overCol = lo.over.rgb / max(1e-4, lo.over.a);
    let overLuma = dot(overCol, vec3f(0.299, 0.587, 0.114));
    let darkVeilDamp = select(1.0, 1.0 - hiProtect * 0.58, overLuma < 0.42);
    let shadowKeep = select(1.0, mix(0.62, 1.0, smoothstep(0.006, 0.09, dot(origLin, vec3f(0.2126, 0.7152, 0.0722)))), hdrMode && overLuma >= 0.42);
    effOverA = overA * darkVeilDamp * shadowKeep;
  }
  let scr = clamp(lo.screen * w, vec3f(0.0), vec3f(1.0));
  if (hdrMode) {
    if (effOverA > 0.0005) {
      lin = srgbToLinear(overCol) * effOverA + lin * (1.0 - effOverA);
    }
    if (max(scr.r, max(scr.g, scr.b)) > 0.0005) {
      lin += srgbToLinear(scr) * 1.15;
    }
    return vec4f(max(lin, vec3f(0.0)) * base.a, base.a);
  }
  var rgb = linearToSrgb(lin);
  if (effOverA > 0.0005) {
    rgb = overCol * effOverA + rgb * (1.0 - effOverA);
  }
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
fn finalizeColor(c: vec4f, pixelPos: vec2f) -> vec4f {
  if (u.qualityParams.w > 0.5) { return c; }
  if (u.qualityParams.x > 0.5) {
    return ditherOut(vec4f(linearToSrgb(tonemapHdr(c.rgb)) * c.a, c.a), pixelPos);
  }
  return ditherOut(c, pixelPos);
}

// Entry 1: Single-pass standard shots and cross-dissolves.
fn fsMain(in: VSOut) -> vec4f {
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
  let isDissolveTex = texMode >= 1.5;
  let frontHasSceneSeg = hasBaseTex && u.pointerExtra.w > 0.5;

  let frontTexSize = select(u.texSizes.xy, u.texSizes.zw, isDissolveTex);
  let frontOrbit = u.camera3dParams.xy;
  let backOrbit = u.camera3dParams.zw;
  var frontLayer: LayerOut;
  var frontOut: vec4f;
  if (isDissolveTex) {
    let frontRes = sampleScene(
      frontTex, frontDepthTex, frontBgTex, frontTexSize, uv, res, u.cam, camAngle, camBlur, rackActive,
      t, cueT, lightCueT, atmo, light, shotSeed, frontDp, true, frontHasSceneSeg, frontOrbit, false
    );
    frontLayer = renderLayer(
      uv, res, t, cueT, lightCueT, atmo, light, u.cam, camAngle,
      shotSeed, true, frontDepthTex, frontBgTex, frontNormalAoTex, frontTexSize, frontDp, u.layerAnchor, 0.0, 0.0, false, frontHasSceneSeg, frontRes.px, frontOrbit
    );
    let litFront = applyCursorLight(
      applyLayerToBase(frontRes.color, frontLayer, 1.0, frontRes.color.rgb, false).rgb, uv, res, frontTexSize,
      frontDepthTex, frontBgTex, frontNormalAoTex, frontDp, u.cam, camAngle, frontRes.px, frontHasSceneSeg, frontOrbit
    );
    frontOut = vec4f(litFront, 1.0);
  } else {
    var baseColor = vec4f(0.0);
    var basePx = emptyParallax(frontDp);
    if (hasBaseTex) {
      let baseRes = sampleScene(
        backTex, backDepthTex, backBgTex, frontTexSize, uv, res, u.cam, camAngle, camBlur, rackActive,
        t, cueT, lightCueT, atmo, light, shotSeed, frontDp, true, frontHasSceneSeg, frontOrbit, true
      );
      baseColor = baseRes.color;
      basePx = baseRes.px;
    }
    frontLayer = renderLayer(
      uv, res, t, cueT, lightCueT, atmo, light, u.cam, camAngle,
      shotSeed, hasBaseTex, backDepthTex, backBgTex, backNormalAoTex, frontTexSize, frontDp, u.layerAnchor, 0.0, 0.0, false, frontHasSceneSeg, basePx, frontOrbit
    );
    if (hasBaseTex) {
      let litFront = applyCursorLight(
        applyLayerToBase(baseColor, frontLayer, 1.0, baseColor.rgb, false).rgb, uv, res, frontTexSize,
        backDepthTex, backBgTex, backNormalAoTex, frontDp, u.cam, camAngle, basePx, frontHasSceneSeg, frontOrbit
      );
      frontOut = vec4f(litFront, 1.0);
    } else {
      frontOut = flattenLayerOverlay(frontLayer);
    }
  }

  if (isDissolveTex || (!hasBaseTex && fadeMix < 1.0)) {
    let backDp = backDepthParams();
    var backColor = vec4f(0.0);
    var backPx = emptyParallax(backDp);
    if (isDissolveTex) {
      let backRes = sampleScene(
        backTex, backDepthTex, backBgTex, u.texSizes.xy, uv, res, u.backCam, backCamAngle, backCamBlur, backRackActive,
        backT, backCueT, backLightCueT, backAtmo, backLight, backShotSeed, backDp, true, false, backOrbit, false
      );
      backColor = backRes.color;
      backPx = backRes.px;
    }
    let backLayer = renderLayer(
      uv, res, backT, backCueT, backLightCueT, backAtmo, backLight, u.backCam, backCamAngle,
      backShotSeed, hasBaseTex, backDepthTex, backBgTex, backNormalAoTex, u.texSizes.xy, backDp, vec4f(0.0), 0.0, 0.0, false, false, backPx, backOrbit
    );
    var backOut = flattenLayerOverlay(backLayer);
    if (isDissolveTex) {
      let litBack = applyCursorLight(
        applyLayerToBase(backColor, backLayer, 1.0, backColor.rgb, false).rgb, uv, res, u.texSizes.xy, backDepthTex, backBgTex, backNormalAoTex, backDp, u.backCam, backCamAngle, backPx, false, backOrbit
      );
      backOut = vec4f(litBack, 1.0);
    }
    return mix(backOut, frontOut, fadeMix);
  }

  return frontOut;
}

@fragment
fn fs(in: VSOut) -> @location(0) vec4f {
  let out = fsMain(in);
  if (u.mixParams.w < 0.5) {
    return ditherOut(out, in.pos.xy);
  }
  return finalizeColor(out, in.pos.xy);
}

// Entry 2 (Unified SAM Layer Pass 1): Base still with 3D parallax, camera shake CA, optical rack-focus + MRT parallax cache.
@fragment
fn fsBase(in: VSOut) -> BaseOut {
  let dp = frontDepthParams();
  let res = u.timeParams.xy;
  let t = max(0.0, u.timeParams.z);
  let baseRes = sampleScene(
    backTex, backDepthTex, backBgTex, u.texSizes.xy, in.uv, res, u.cam, u.camExtra.x, u.camExtra.y, u.cueParams.z,
    t, max(0.0, u.cueParams.x), u.lightningParams.x, 0u, 0u, u.mixParams.y, dp, false, false, u.camera3dParams.xy, true
  );
  let baseRgb = select(baseRes.color.rgb, srgbToLinear(baseRes.color.rgb), u.qualityParams.x > 0.5);
  return BaseOut(vec4f(baseRgb, baseRes.color.a), packParallaxData(baseRes.px, in.uv));
}

// Entry 3 (Unified SAM Layer Pass 2): Ping-pong masked & depth-occluded layer reusing fsBase's MRT parallax cache in 1 texel load.
fn fsLayerMain(in: VSOut) -> vec4f {
  let res = u.timeParams.xy;
  let aspect = res.x / max(1.0, res.y);
  let dp = frontDepthParams();
  let t = max(0.0, u.timeParams.z);
  let cueT = max(0.0, u.cueParams.x);
  let lightCueT = u.lightningParams.x;
  let shotSeed = u.mixParams.y;
  let atmo = u.effectIds.x;
  let light = u.effectIds.y;

  let dst = loadExactTexel(backTex, in.pos.xy);
  let camUv = cameraUv(in.uv, u.cam, u.camExtra.x, aspect, dp, u.camera3dParams.xy);
  // Read precomputed parallax UV & metric depth from fsBase's MRT (bound in frontBgTex) — zero ray-march per layer!
  let px = unpackParallaxAt(frontBgTex, in.pos.xy, in.uv, dp);
  let tuv = px.tuv;
  let inside = max(px.inside, dst.a);

  let intensity = clamp(u.layerParams.x, 0.0, 1.0);
  let maskMode = u.layerParams.y;
  let maskRefZ = u.layerParams.z;
  let hasMask = u.layerParams.w > 0.5;
  // maskMode == 4.0 is 3D Emitter mode (a practical 3D light applied "inside" a light-source region radiates across the full 3D room with SAM cast shadows).
  let isEmitterMode = maskMode > 3.5;
  let hasSceneSeg = (maskMode < 0.5 || isEmitterMode) && u.pointerExtra.w > 0.5 && inside > 0.5;
  let hasDepth = dp.hasDepth > 0.5 && dp.depthStrength > 0.01 && inside > 0.5;
  var zScene = select(dp.subjectZ, px.zScene, hasDepth);
  let layerNeedsZ = maskMode >= 2.5 || atmo == 1u || atmo == 3u || atmo == 5u || atmo == 7u || atmo == 9u;
  if (hasDepth && hasSceneSeg && layerNeedsZ) {
    zScene = snapDepthWithSceneSeg(zScene, tuv, dp, 0.04);
  }

  var maskW = 1.0;
  if (maskMode > 0.5 && !isEmitterMode) {
    let rawMask = select(0.0, textureSampleLevel(maskTex, texSampler, tuv, 0.0).a * inside, hasMask);
    let supportsWrap = atmo == 3u || atmo == 6u || atmo == 7u || light == 1u || light == 3u || light == 5u || light == 8u || light == 11u || light == 12u;
    let rimWrap = select(0.0, smoothstep(0.04, 0.48, rawMask) * smoothstep(0.96, 0.42, rawMask) * 0.24, hasMask && supportsWrap);
    if (maskMode < 1.5) { // inside
      maskW = rawMask;
    } else if (maskMode < 2.5) { // outside
      maskW = clamp(select(1.0, 1.0 - rawMask, hasMask) + rimWrap, 0.0, 1.0);
    } else { // behind: outside silhouette + clean depth-occlusion behind object's metric depth + subtle rim light-wrap
      var baseOut = select(1.0, 1.0 - rawMask, hasMask);
      if (hasDepth && maskRefZ > 0.05) {
        let occ = smoothstep(maskRefZ * 0.90, maskRefZ * 1.04, zScene);
        baseOut *= mix(1.0, occ, dp.depthStrength);
      }
      maskW = clamp(baseOut + rimWrap, 0.0, 1.0);
    }
  }

  let weight = maskW * intensity;
  let forceOpaque = u.mixParams.w >= 1.5;
  if (weight <= 0.001) {
    return vec4f(dst.rgb, select(dst.a, 1.0, forceOpaque));
  }

  let hdrMode = u.qualityParams.x > 0.5;
  var rgb = dst.rgb;
  if (inside > 0.0) {
    let effMaskMode = select(maskMode, 0.0, isEmitterMode);
    let dist = computeDistortion(camUv, aspect, t, cueT, lightCueT, atmo, light, 0.0, shotSeed, u.cam, dp, zScene, hasDepth, effMaskMode, maskRefZ, u.camera3dParams.xy);
    let wOff = dist.xy * weight;
    let wCa = dist.z * weight;
    let sampleUv = clamp(in.uv + wOff, vec2f(0.001), vec2f(0.999));
    if (abs(wOff.x) + abs(wOff.y) > 0.00025 || wCa > 0.0001) {
      rgb = textureSampleLevel(backTex, texSampler, sampleUv, 0.0).rgb;
      if (wCa > 0.0001) {
        let radial = (in.uv - vec2f(0.5)) * wCa;
        rgb.r = textureSampleLevel(backTex, texSampler, clamp(sampleUv + radial, vec2f(0.001), vec2f(0.999)), 0.0).r;
        rgb.b = textureSampleLevel(backTex, texSampler, clamp(sampleUv - radial, vec2f(0.001), vec2f(0.999)), 0.0).b;
      }
    }

    if (u.qualityParams.y < 0.5 && effectNeedsBloom(atmo, light, dist.z, cueT)) {
      let texel = vec2f(1.0) / max(vec2f(64.0), res * 0.45);
      let rBlur = texel * 6.5;
      var blur = vec3f(0.0);
      for (var i: i32 = 0; i < 4; i++) {
        let bTap = textureSampleLevel(backTex, texSampler, clamp(sampleUv + BLOOM_TAPS4[i] * rBlur, vec2f(0.001), vec2f(0.999)), 0.0).rgb;
        if (hdrMode) {
          blur += linearToSrgb(tonemapHdr(bTap));
        } else {
          blur += bTap;
        }
      }
      blur *= 0.25;
      if (hdrMode) {
        let sRgb = linearToSrgb(tonemapHdr(rgb));
        rgb = max(rgb, srgbToLinear(applyHighlightBloom(sRgb, blur, t, cueT, lightCueT, atmo, light, shotSeed, weight)));
      } else {
        rgb = applyHighlightBloom(rgb, blur, t, cueT, lightCueT, atmo, light, shotSeed, weight);
      }
    }

    rgb = applyColorGrade(rgb, in.uv, res, t, atmo, light, weight, zScene, dp, hasDepth, hdrMode);
  }

  let frontStillRgb = textureSampleLevel(frontTex, texSampler, tuv, 0.0).rgb;
  let dstApproxSrgb = select(dst.rgb, linearToSrgb(min(max(dst.rgb, vec3f(0.0)), vec3f(1.0))), hdrMode);
  let origRgb = select(dstApproxSrgb, frontStillRgb, inside > 0.5);
  let lo = renderLayer(
    in.uv, res, t, cueT, lightCueT, atmo, light, u.cam, u.camExtra.x, shotSeed,
    true, backDepthTex, backBgTex, backNormalAoTex, u.texSizes.xy, dp, u.layerAnchor, select(maskMode, 0.0, isEmitterMode), maskRefZ, select(hasMask, false, isEmitterMode), hasSceneSeg, px, u.camera3dParams.xy
  );
  let baseRgbIn = select(clamp(rgb, vec3f(0.0), vec3f(1.0)), max(rgb, vec3f(0.0)), hdrMode);
  let composited = applyLayerToBase(vec4f(baseRgbIn, max(inside, dst.a)), lo, weight, origRgb, hdrMode);
  return vec4f(composited.rgb, select(max(composited.a, dst.a), 1.0, forceOpaque));
}

@fragment
fn fsLayer(in: VSOut) -> @location(0) vec4f {
  return fsLayerMain(in);
}

@fragment
fn fsLayerPresent(in: VSOut) -> @location(0) vec4f {
  return finalizeColor(fsLayerMain(in), in.pos.xy);
}

// Entry 4 (Unified SAM Layer Pass 3): Present single RT or cross-dissolve backRT -> frontRT + interactive 3D cursor light.
fn fsCompositeMain(in: VSOut) -> vec4f {
  let res = u.timeParams.xy;
  let backSample = loadExactTexel(backTex, in.pos.xy);
  let frontDp = frontDepthParams();
  let hasSeg = u.pointerExtra.w > 0.5;
  let ptrActive = clamp(u.pointerParams.z, 0.0, 1.0) > 0.01 && u.pointerParams.w >= 0.5 && u.pointerParams.w <= 1.5;
  if (u.mixParams.w >= 1.5) {
    let frontSample = loadExactTexel(frontTex, in.pos.xy);
    if (!ptrActive) {
      return vec4f(mix(backSample.rgb, frontSample.rgb, clamp(u.mixParams.x, 0.0, 1.0)), 1.0);
    }
    let backDp = backDepthParams();
    let backPx = unpackParallaxAt(backBgTex, in.pos.xy, in.uv, backDp);
    let frontPx = unpackParallaxAt(frontBgTex, in.pos.xy, in.uv, frontDp);
    let backLit = applyCursorLight(
      backSample.rgb, in.uv, res, u.texSizes.xy, backDepthTex, backBgTex, backNormalAoTex, backDp, u.backCam, u.camExtra.z, backPx, false, u.camera3dParams.zw
    );
    let frontLit = applyCursorLight(
      frontSample.rgb, in.uv, res, u.texSizes.zw, frontDepthTex, frontBgTex, frontNormalAoTex, frontDp, u.cam, u.camExtra.x, frontPx, hasSeg, u.camera3dParams.xy
    );
    return vec4f(mix(backLit, frontLit, clamp(u.mixParams.x, 0.0, 1.0)), 1.0);
  }
  if (!ptrActive) {
    return vec4f(backSample.rgb, 1.0);
  }
  let backPx = unpackParallaxAt(backBgTex, in.pos.xy, in.uv, frontDp);
  let lit = applyCursorLight(
    backSample.rgb, in.uv, res, u.texSizes.xy, backDepthTex, backBgTex, backNormalAoTex, frontDp, u.cam, u.camExtra.x, backPx, hasSeg, u.camera3dParams.xy
  );
  return vec4f(lit, 1.0);
}

@fragment
fn fsComposite(in: VSOut) -> @location(0) vec4f {
  return finalizeColor(fsCompositeMain(in), in.pos.xy);
}
`;

// One-time per-shot GPU prepass shaders for artifact-free 2.5D parallax & zero-cost runtime normals/AO:
// 1) fsRefineDepth: Color-guided silhouette snapping + bilateral floor/wall denoising.
// 2) fsBakeNormalAo: Precomputed multi-scale edge-aware view-space normal + 8-direction curvature AO.
// 3) fsBgSeed: Identifies clean background pixels while eroding a safety margin around foreground cliffs.
// 4) fsBgInpaint: Multi-scale depth-respecting background propagation + harmonic relaxation behind silhouettes.
export const WGSL_PREP = /* wgsl */ `
struct PrepUniforms {
  // x: stride (in target texels), y: mode (0 = fill, 1 = relax), z: invMin, w: invMax
  params: vec4f,
  // x: fPxNorm, y: texW, z: texH, w: reserved
  geom: vec4f,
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

const PREP_RG8_DECODE = vec2f(256.0 / 257.0, 1.0 / 257.0);
const PREP_RING_DIRS = array<vec2i, 8>(
  vec2i(1, 0), vec2i(-1, 0), vec2i(0, 1), vec2i(0, -1),
  vec2i(1, 1), vec2i(-1, 1), vec2i(1, -1), vec2i(-1, -1)
);
const PREP_BG_DIRS = array<vec2f, 8>(
  vec2f(1.0, 0.0), vec2f(-1.0, 0.0), vec2f(0.0, 1.0), vec2f(0.0, -1.0),
  vec2f(0.7071, 0.7071), vec2f(-0.7071, 0.7071), vec2f(0.7071, -0.7071), vec2f(-0.7071, -0.7071)
);
const PREP_DIR_WEIGHTS = array<f32, 8>(1.0, 1.0, 1.0, 1.0, 0.65, 0.65, 0.65, 0.65);

fn decodeDepthCoord(tex: texture_2d<f32>, c: vec2i, dims: vec2i) -> vec2f {
  let px = textureLoad(tex, clamp(c, vec2i(0), dims - vec2i(1)), 0);
  return vec2f(dot(px.rg, PREP_RG8_DECODE), px.b);
}

fn decodeRefinedUv(tex: texture_2d<f32>, uv: vec2f, dims: vec2i) -> f32 {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  return dot(textureLoad(tex, c, 0).rg, PREP_RG8_DECODE);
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
  let cTap = decodeDepthCoord(texB, coord, dims);
  let cD = cTap.x;
  let cSky = cTap.y;

  // Tight neighborhood range check preserves smooth surfaces (faces, walls, floors) bit-exact.
  let rTight = clamp(i32(round(f32(max(dims.x, dims.y)) / 320.0)), 2, 4);
  var tightMin = cD;
  var tightMax = cD;
  for (var i: i32 = 0; i < 8; i++) {
    let dN = decodeDepthCoord(texB, coord + PREP_RING_DIRS[i] * rTight, dims).x;
    tightMin = min(tightMin, dN);
    tightMax = max(tightMax, dN);
  }
  let tightSpan = tightMax - tightMin;
  if (tightSpan < 0.055) {
    // Edge-preserving 3x3 bilateral depth denoising (inspired by playbanana3):
    // smooths monocular depth quantization/micro-ripples on floors, walls, and faces while preserving sharp edges.
    if (tightSpan < 0.0004) {
      return encodeDepthOut(cD, cSky);
    }
    var sumD = 0.0;
    var wSum = 0.0;
    let sigma = 0.010;
    for (var dy: i32 = -1; dy <= 1; dy++) {
      for (var dx: i32 = -1; dx <= 1; dx++) {
        let qD = decodeDepthCoord(texB, coord + vec2i(dx, dy), dims).x;
        let diff = (qD - cD) / sigma;
        let wt = exp(-diff * diff);
        sumD += qD * wt;
        wSum += wt;
      }
    }
    return encodeDepthOut(sumD / max(1e-5, wSum), cSky);
  }

  // Contiguous 5x5 inner window (1px stride, zero stair-stepping!) + 2 outer plateau rings covering wide Depth Pro 2 ramps.
  let rOuter = clamp(i32(round(f32(max(dims.x, dims.y)) / 95.0)), 6, 12);
  let rMid = max(3, rOuter / 2);

  var winMin = tightMin;
  var winMax = tightMax;
  var innerTaps: array<vec2f, 25>;
  var idxIn: i32 = 0;
  for (var dy: i32 = -2; dy <= 2; dy++) {
    for (var dx: i32 = -2; dx <= 2; dx++) {
      let qTap = decodeDepthCoord(texB, coord + vec2i(dx, dy), dims);
      innerTaps[idxIn] = qTap;
      idxIn += 1;
      winMin = min(winMin, qTap.x);
      winMax = max(winMax, qTap.x);
    }
  }
  var ringTaps: array<vec2f, 16>;
  for (var i: i32 = 0; i < 8; i++) {
    let tM = decodeDepthCoord(texB, coord + PREP_RING_DIRS[i] * rMid, dims);
    let tO = decodeDepthCoord(texB, coord + PREP_RING_DIRS[i] * rOuter, dims);
    ringTaps[i * 2] = tM;
    ringTaps[i * 2 + 1] = tO;
    winMin = min(winMin, min(tM.x, tO.x));
    winMax = max(winMax, max(tM.x, tO.x));
  }
  let winSpan = winMax - winMin;
  if (winSpan < 0.06) {
    return encodeDepthOut(cD, cSky);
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

  idxIn = 0;
  for (var dy: i32 = -2; dy <= 2; dy++) {
    for (var dx: i32 = -2; dx <= 2; dx++) {
      let qTap = innerTaps[idxIn];
      idxIn += 1;
      if (qTap.x < fgThresh && qTap.x > bgThresh) {
        continue;
      }
      let qCoord = clamp(coord + vec2i(dx, dy), vec2i(0), dims - vec2i(1));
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
      let qTap = ringTaps[i * 2 + ring];
      if (qTap.x < fgThresh && qTap.x > bgThresh) {
        continue;
      }
      let rad = select(rMid, rOuter, ring == 1);
      let off = PREP_RING_DIRS[i] * rad;
      let qCoord = clamp(coord + off, vec2i(0), dims - vec2i(1));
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
    return encodeDepthOut(cD, cSky);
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

fn prepDepthMeters(tex: texture_2d<f32>, uv: vec2f, dims: vec2i, invMin: f32, invSpan: f32) -> f32 {
  let uNorm = decodeRefinedUv(tex, uv, dims);
  return clamp(1.0 / max(invMin + uNorm * invSpan, 1e-4), 0.1, 150.0);
}

fn prepUnproject(uv: vec2f, z: f32, texSize: vec2f, invFPx: f32) -> vec3f {
  return vec3f((uv - vec2f(0.5)) * texSize * (z * invFPx), z);
}

fn prepEdgeNormal(
  uv: vec2f,
  p0: vec3f,
  z0: f32,
  stepUv: vec2f,
  zCard: vec4f,
  texSize: vec2f,
  invFPx: f32,
  fallback: vec3f
) -> vec3f {
  let pL = prepUnproject(uv - vec2f(stepUv.x, 0.0), zCard.x, texSize, invFPx);
  let pR = prepUnproject(uv + vec2f(stepUv.x, 0.0), zCard.y, texSize, invFPx);
  let pU = prepUnproject(uv - vec2f(0.0, stepUv.y), zCard.z, texSize, invFPx);
  let pD = prepUnproject(uv + vec2f(0.0, stepUv.y), zCard.w, texSize, invFPx);
  let pX = select(p0 - pL, pR - p0, abs(zCard.y - z0) < abs(z0 - zCard.x));
  let pY = select(p0 - pU, pD - p0, abs(zCard.w - z0) < abs(z0 - zCard.z));
  let cN = cross(pY, pX);
  let nLen = length(cN);
  var n = select(fallback, cN / max(1e-5, nLen), nLen > 1e-6);
  if (n.z > 0.0) { n = -n; }
  return n;
}

fn prepAoContrib(z0: f32, zTap: f32, range: f32) -> f32 {
  let delta = z0 - zTap;
  if (delta <= 0.015 || delta >= range) {
    return 0.0;
  }
  return smoothstep(0.015, range * 0.55, delta) * (1.0 - smoothstep(range * 0.60, range, delta));
}

// Pass 1b: Precompute smooth multi-scale edge-aware view-space normal + 8-direction curvature AO once per shot
// (texB = refined RG8+sky depth). Encoded as (nx*0.5+0.5, ny*0.5+0.5, clamp(-nz, 0, 1), ao).
@fragment
fn fsBakeNormalAo(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;
  let dDims = vec2i(textureDimensions(texB));
  let invMin = p.params.z;
  let invSpan = max(1e-4, p.params.w - invMin);
  let texSize = max(vec2f(16.0), p.geom.yz);
  let fPx = max(16.0, p.geom.x * max(texSize.x, texSize.y));
  let invFPx = 1.0 / fPx;

  let z0 = prepDepthMeters(texB, uv, dDims, invMin, invSpan);
  let p0 = prepUnproject(uv, z0, texSize, invFPx);
  let s1 = vec2f(1.8) / texSize;
  let s2 = vec2f(4.2) / texSize;

  let zCard1 = vec4f(
    prepDepthMeters(texB, uv - vec2f(s1.x, 0.0), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv + vec2f(s1.x, 0.0), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv - vec2f(0.0, s1.y), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv + vec2f(0.0, s1.y), dDims, invMin, invSpan)
  );
  let n1 = prepEdgeNormal(uv, p0, z0, s1, zCard1, texSize, invFPx, vec3f(0.0, 0.0, -1.0));

  let zCard2 = vec4f(
    prepDepthMeters(texB, uv - vec2f(s2.x, 0.0), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv + vec2f(s2.x, 0.0), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv - vec2f(0.0, s2.y), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv + vec2f(0.0, s2.y), dDims, invMin, invSpan)
  );
  let n2 = prepEdgeNormal(uv, p0, z0, s2, zCard2, texSize, invFPx, n1);
  let maxJump = max(max(abs(zCard2.y - z0), abs(zCard2.x - z0)), max(abs(zCard2.w - z0), abs(zCard2.z - z0))) / max(0.35, z0);
  let wideWeight = 0.55 * (1.0 - smoothstep(0.14, 0.42, maxJump));
  var n = normalize(mix(n1, n2, wideWeight));
  if (n.z > 0.0) { n = -n; }

  // 8-direction local curvature AO (reuses the 4 cardinal outer taps + 4 diagonal taps).
  let stepUv = vec2f(4.0) / max(vec2f(64.0), texSize);
  let range = min(0.32, max(0.08, z0 * 0.09));
  var occ = prepAoContrib(z0, zCard2.x, range) + prepAoContrib(z0, zCard2.y, range)
          + prepAoContrib(z0, zCard2.z, range) + prepAoContrib(z0, zCard2.w, range);
  let diagOff = array<vec2f, 4>(
    vec2f( stepUv.x,  stepUv.y), vec2f(-stepUv.x,  stepUv.y),
    vec2f( stepUv.x, -stepUv.y), vec2f(-stepUv.x, -stepUv.y)
  );
  for (var i: i32 = 0; i < 4; i++) {
    occ += prepAoContrib(z0, prepDepthMeters(texB, uv + diagOff[i], dDims, invMin, invSpan), range);
  }
  let ao = 1.0 - clamp(occ * 0.045, 0.0, 0.16);
  return vec4f(n.x * 0.5 + 0.5, n.y * 0.5 + 0.5, clamp(-n.z, 0.0, 1.0), ao);
}

// Pass 2: Seed clean background pixels (texA = still RGB, texB = rgba16float refinedDepth).
@fragment
fn fsBgSeed(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;
  let dDims = vec2i(textureDimensions(texB));
  let dTexel = vec2f(1.0) / vec2f(dDims);
  let maxDim = f32(max(dDims.x, dDims.y));
  let cD = decodeRefinedUv(texB, uv, dDims);
  let cRgb = textureSampleLevel(texA, prepSampler, uv, 0.0).rgb;

  // Eroded halo radius clears wispy backlit hair / anti-aliased edge bleed outside foreground cliffs.
  let rHalo = max(3.5, maxDim * 0.0058);
  let rMid = max(8.0, maxDim * 0.0105);
  let rFar = max(14.0, maxDim * 0.0185);

  var nearMaxD = cD;
  var minD = cD;
  var bgSupport: i32 = 0;

  for (var i: i32 = 0; i < 8; i++) {
    let dir = PREP_BG_DIRS[i];
    let dHalf = decodeRefinedUv(texB, clamp(uv + dir * (rHalo * 0.5) * dTexel, vec2f(0.0), vec2f(1.0)), dDims);
    let dHalo = decodeRefinedUv(texB, clamp(uv + dir * rHalo * dTexel, vec2f(0.0), vec2f(1.0)), dDims);
    let dMid = decodeRefinedUv(texB, clamp(uv + dir * rMid * dTexel, vec2f(0.0), vec2f(1.0)), dDims);
    let dFar = decodeRefinedUv(texB, clamp(uv + dir * rFar * dTexel, vec2f(0.0), vec2f(1.0)), dDims);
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
// (texA = current bgPing RGBA, texB = rgba16float refinedDepth).
@fragment
fn fsBgInpaint(in: VSOut) -> @location(0) vec4f {
  let bgDims = vec2i(textureDimensions(texA));
  let dDims = vec2i(textureDimensions(texB));
  let coord = clamp(vec2i(floor(in.uv * vec2f(bgDims))), vec2i(0), bgDims - vec2i(1));
  let cur = textureLoad(texA, coord, 0);
  let uv = (vec2f(coord) + vec2f(0.5)) / vec2f(bgDims);
  let dOrig = decodeRefinedUv(texB, uv, dDims);
  let s = max(1, i32(round(p.params.x)));

  // Relax pass: gently smooth only filled/halo pixels using same-layer clean background neighbors.
  if (p.params.y >= 0.5) {
    if (cur.a <= 0.002) {
      return cur;
    }
    let curD = decodeBgAlpha(cur.a);
    let rCheck = vec2f(2.0) / vec2f(bgDims);
    var maxNearOrig = dOrig;
    maxNearOrig = max(maxNearOrig, decodeRefinedUv(texB, clamp(uv + vec2f(rCheck.x, 0.0), vec2f(0.0), vec2f(1.0)), dDims));
    maxNearOrig = max(maxNearOrig, decodeRefinedUv(texB, clamp(uv - vec2f(rCheck.x, 0.0), vec2f(0.0), vec2f(1.0)), dDims));
    maxNearOrig = max(maxNearOrig, decodeRefinedUv(texB, clamp(uv + vec2f(0.0, rCheck.y), vec2f(0.0), vec2f(1.0)), dDims));
    maxNearOrig = max(maxNearOrig, decodeRefinedUv(texB, clamp(uv - vec2f(0.0, rCheck.y), vec2f(0.0), vec2f(1.0)), dDims));
    if ((dOrig - curD) < 0.03 && (maxNearOrig - curD) < 0.055) {
      return cur;
    }
    var rgbSum = cur.rgb * 1.5;
    var dSum = curD * 1.5;
    var wSum = 1.5;
    for (var i: i32 = 0; i < 8; i++) {
      let n = textureLoad(texA, clamp(coord + PREP_RING_DIRS[i] * s, vec2i(0), bgDims - vec2i(1)), 0);
      if (n.a > 0.002) {
        let nD = decodeBgAlpha(n.a);
        if (abs(nD - curD) < 0.065) {
          let w = PREP_DIR_WEIGHTS[i];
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

  // Cache all 8 neighbor loads once instead of fetching twice across min-scan and weighted blend.
  var nBuf: array<vec4f, 8>;
  var nDepths: array<f32, 8>;
  var minDeeperD = 2.0;
  var minAnyD = 2.0;
  for (var i: i32 = 0; i < 8; i++) {
    let n = textureLoad(texA, clamp(coord + PREP_RING_DIRS[i] * s, vec2i(0), bgDims - vec2i(1)), 0);
    nBuf[i] = n;
    if (n.a > 0.002) {
      let nD = decodeBgAlpha(n.a);
      nDepths[i] = nD;
      if (nD < dOrig - 0.035) {
        minDeeperD = min(minDeeperD, nD);
      }
      if (nD <= dOrig + 0.04) {
        minAnyD = min(minAnyD, nD);
      }
    } else {
      nDepths[i] = -1.0;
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
    let nD = nDepths[i];
    if (nD >= 0.0) {
      let ok = select(nD <= dOrig + 0.04, nD < dOrig - 0.035, useDeeper);
      if (ok) {
        let w = PREP_DIR_WEIGHTS[i] * exp(-max(0.0, nD - targetMin) * 14.0);
        rgbSum += nBuf[i].rgb * w;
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

fn prepSrgbToLinear(c: vec3f) -> vec3f {
  let lo = c / 12.92;
  let hi = pow(max((c + vec3f(0.055)) / 1.055, vec3f(0.0)), vec3f(2.4));
  return select(hi, lo, c <= vec3f(0.04045));
}

fn prepLinearToSrgb(c: vec3f) -> vec3f {
  let cl = max(c, vec3f(0.0));
  let lo = cl * 12.92;
  let hi = 1.055 * pow(cl, vec3f(1.0 / 2.4)) - vec3f(0.055);
  return clamp(select(hi, lo, cl <= vec3f(0.0031308)), vec3f(0.0), vec3f(1.0));
}

fn prepTonemapHdr(c_in: vec3f) -> vec3f {
  let c = max(c_in, vec3f(0.0));
  let peak = max(c.r, max(c.g, c.b));
  let shoulder = 0.78;
  if (peak <= shoulder) { return c; }
  let over = peak - shoulder;
  let newPeak = shoulder + (1.0 - shoulder) * (over / (over + (1.0 - shoulder)));
  let mapped = c * (newPeak / max(peak, 1e-5));
  let desat = smoothstep(shoulder, 2.2, peak) * 0.35;
  return mix(mapped, vec3f(newPeak), desat);
}

fn prepHash21(q_in: vec2f) -> f32 {
  var q = fract(q_in * vec2f(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
}

fn prepBloomThresh(col: vec3f, thresh: f32, knee: f32) -> vec3f {
  let br = max(col.r, max(col.g, col.b));
  var rq = clamp(br - thresh + knee, 0.0, 2.0 * knee);
  rq = (rq * rq) / max(4.0 * knee, 1e-4);
  let soft = max(rq, br - thresh) / max(br, 1e-4);
  return col * soft;
}

fn prepKarisBox(c0: vec3f, c1: vec3f, c2: vec3f, c3: vec3f) -> vec3f {
  let avg = (c0 + c1 + c2 + c3) * 0.25;
  let luma = dot(avg, vec3f(0.2126, 0.7152, 0.0722));
  return avg * (1.0 / (1.0 + max(0.0, luma)));
}

fn prepSampleBloomSrc(uv: vec2f, isLinear: bool) -> vec3f {
  let c = max(textureSampleLevel(texA, prepSampler, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb, vec3f(0.0));
  if (isLinear) { return c; }
  return prepSrgbToLinear(min(c, vec3f(1.0)));
}

// 13-tap Jimenez downsample with Karis firefly suppression and soft-knee bright-pass on pass 0.
@fragment
fn fsBloomDown(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;
  let tx = p.params.xy;
  let thresh = p.params.z;
  let knee = p.params.w;
  let isLinear = p.geom.w > 0.5;

  let a = prepSampleBloomSrc(uv + vec2f(-2.0, -2.0) * tx, isLinear);
  let b = prepSampleBloomSrc(uv + vec2f( 0.0, -2.0) * tx, isLinear);
  let c = prepSampleBloomSrc(uv + vec2f( 2.0, -2.0) * tx, isLinear);
  let d = prepSampleBloomSrc(uv + vec2f(-1.0, -1.0) * tx, isLinear);
  let e = prepSampleBloomSrc(uv + vec2f( 1.0, -1.0) * tx, isLinear);
  let f = prepSampleBloomSrc(uv + vec2f(-2.0,  0.0) * tx, isLinear);
  let g = prepSampleBloomSrc(uv, isLinear);
  let h = prepSampleBloomSrc(uv + vec2f( 2.0,  0.0) * tx, isLinear);
  let i = prepSampleBloomSrc(uv + vec2f(-1.0,  1.0) * tx, isLinear);
  let j = prepSampleBloomSrc(uv + vec2f( 1.0,  1.0) * tx, isLinear);
  let k = prepSampleBloomSrc(uv + vec2f(-2.0,  2.0) * tx, isLinear);
  let l = prepSampleBloomSrc(uv + vec2f( 0.0,  2.0) * tx, isLinear);
  let m = prepSampleBloomSrc(uv + vec2f( 2.0,  2.0) * tx, isLinear);

  var outCol: vec3f;
  if (thresh > 0.0) {
    let g0 = prepKarisBox(prepBloomThresh(d, thresh, knee), prepBloomThresh(e, thresh, knee), prepBloomThresh(i, thresh, knee), prepBloomThresh(j, thresh, knee));
    let g1 = prepKarisBox(prepBloomThresh(a, thresh, knee), prepBloomThresh(b, thresh, knee), prepBloomThresh(f, thresh, knee), prepBloomThresh(g, thresh, knee));
    let g2 = prepKarisBox(prepBloomThresh(b, thresh, knee), prepBloomThresh(c, thresh, knee), prepBloomThresh(g, thresh, knee), prepBloomThresh(h, thresh, knee));
    let g3 = prepKarisBox(prepBloomThresh(f, thresh, knee), prepBloomThresh(g, thresh, knee), prepBloomThresh(k, thresh, knee), prepBloomThresh(l, thresh, knee));
    let g4 = prepKarisBox(prepBloomThresh(g, thresh, knee), prepBloomThresh(h, thresh, knee), prepBloomThresh(l, thresh, knee), prepBloomThresh(m, thresh, knee));
    outCol = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
  } else {
    outCol = g * 0.125 + (a + c + k + m) * 0.03125 + (b + f + h + l) * 0.0625 + (d + e + i + j) * 0.125;
  }
  return vec4f(max(outCol, vec3f(0.0)), 1.0);
}

// 9-tap tent filter upsample accumulating texA into texB.
@fragment
fn fsBloomUp(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;
  let r = p.params.xy * p.params.z;
  let w = p.params.w;
  var acc = textureSampleLevel(texA, prepSampler, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb * 4.0;
  acc += (textureSampleLevel(texA, prepSampler, clamp(uv + vec2f(-r.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb
        + textureSampleLevel(texA, prepSampler, clamp(uv + vec2f( r.x, 0.0), vec2f(0.0), vec2f(1.0)), 0.0).rgb
        + textureSampleLevel(texA, prepSampler, clamp(uv + vec2f(0.0, -r.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb
        + textureSampleLevel(texA, prepSampler, clamp(uv + vec2f(0.0,  r.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb) * 2.0;
  acc += textureSampleLevel(texA, prepSampler, clamp(uv + vec2f(-r.x, -r.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb
       + textureSampleLevel(texA, prepSampler, clamp(uv + vec2f( r.x, -r.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb
       + textureSampleLevel(texA, prepSampler, clamp(uv + vec2f(-r.x,  r.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb
       + textureSampleLevel(texA, prepSampler, clamp(uv + vec2f( r.x,  r.y), vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  let prev = textureSampleLevel(texB, prepSampler, clamp(uv, vec2f(0.0), vec2f(1.0)), 0.0).rgb;
  return vec4f(max(prev + acc * (w / 16.0), vec3f(0.0)), 1.0);
}

// Final combine: scene (HDR linear or sRGB) + multi-scale bloom -> filmic shoulder tone-map -> sRGB -> dither.
@fragment
fn fsPostPresent(in: VSOut) -> @location(0) vec4f {
  let uv = clamp(in.uv, vec2f(0.0), vec2f(1.0));
  let scene = textureSampleLevel(texA, prepSampler, uv, 0.0);
  let bloom = max(textureSampleLevel(texB, prepSampler, uv, 0.0).rgb, vec3f(0.0));
  let hdrMode = p.params.y > 0.5;
  var lin = select(prepSrgbToLinear(clamp(scene.rgb, vec3f(0.0), vec3f(1.0))), max(scene.rgb, vec3f(0.0)), hdrMode);
  lin += bloom * p.params.x;
  let mapped = select(prepLinearToSrgb(clamp(lin, vec3f(0.0), vec3f(1.0))), prepLinearToSrgb(prepTonemapHdr(lin)), hdrMode);
  let f = floor(max(0.0, p.params.z) * 24.0);
  let o = vec2f(fract(f * 0.61803) * 97.0, fract(f * 0.38197) * 61.0);
  let n = prepHash21(in.pos.xy + o) + prepHash21(in.pos.xy.yx + o.yx + vec2f(31.7, 11.3)) - 1.0;
  let dMask = step(vec3f(1e-4), mapped);
  let outRgb = clamp(mapped + dMask * (n * (1.0 / 255.0) * scene.a), vec3f(0.0), vec3f(scene.a));
  return vec4f(outRgb, scene.a);
}
`;

export const WGSL = [
  WGSL_UNIFORMS_AND_COMMON,
  WGSL_DEPTH_AND_GEOMETRY,
  WGSL_PARTICLES_AND_OPTICS,
  WGSL_LAYER_RENDERER,
  WGSL_ENTRY_POINTS,
].join("\n");
