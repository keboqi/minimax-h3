// Modular WGSL shader sources for Sound Stage's WebGPU effects compositor.
// Split into logical sections so uniforms, depth/parallax/lighting math, procedural
// atmosphere/lighting layers, and fragment entry points stay maintainable.

// Shared color/tonemap/hash/depth-decode primitives interpolated into both WGSL and WGSL_PREP
// so runtime shading and prep/post-processing stay single-sourced and numerically identical.
const WGSL_SHARED_PRIMITIVES = /* wgsl */ `
// Exact 1-FMA tap decoder for 16-bit packed RG8 inverse depth + B sky mask (65535 == 255 * 257).
const RG8_DECODE = vec2f(256.0 / 257.0, 1.0 / 257.0);

fn hash21(p: vec2f) -> f32 {
  var q = fract(p * vec2f(123.34, 456.21));
  q += dot(q, q + 45.32);
  return fract(q.x * q.y);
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

fn linearToSrgb(c: vec3f) -> vec3f {
  let cl = max(c, vec3f(0.0));
  let lo = cl * 12.92;
  let hi = 1.055 * pow(cl, vec3f(1.0 / 2.4)) - vec3f(0.055);
  return clamp(select(hi, lo, cl <= vec3f(0.0031308)), vec3f(0.0), vec3f(1.0));
}
`;

const WGSL_UNIFORMS_AND_COMMON = /* wgsl */ `
struct Uniforms {
  // x: width, y: height, z: time, w: backTime
  timeParams: vec4f,
  // x: fadeMix (0..1), y: shotSeed, z: backShotSeed (ambient share in fsLayer), w: texMode (0 = overlay, 1 = single tex, 2 = dissolve pair)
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
  // x: transitionMode (reproject in fsTemporal), y: whipDir, z: separate lens pass, w: half-resolution volume field
  transitionParams: vec4f,
  // Pairs of (anchor.xy, depth, preset) and (tinted radiance.rgb, type*16 + motion).
  airLights: array<vec4f, 4>,
  // x: history weight, y: sample phase, z: cursor light power, w: cursor spot
  airControl: vec4f,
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
  texSize: vec2f,
};

// Cached per-pixel parallax mapping & surface depth shared across sampleScene, renderLayer, and applyCursorLight.
struct ParallaxSample {
  tuv: vec2f,
  inside: f32,
  zScene: f32,
  skyScene: f32,
  valid: bool,
  revealed: bool,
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
    u.depthAnchors0, u.depthAnchors1.xy, u.depthAnchors1.zw, u.lightningParams.z, u.texSizes.xy
  );
}

fn backDepthParams() -> DepthParams {
  return DepthParams(
    u.backDepthMeta0.x, u.backDepthMeta0.y, u.backDepthMeta0.z, u.backDepthMeta0.w,
    u.backDepthMeta1.x, u.backDepthMeta1.y, u.backDepthMeta1.z, u.backDepthMeta1.w,
    u.backDepthMeta2.x, u.backDepthMeta2.y, u.backDepthMeta2.z, u.backDepthMeta2.w,
    u.backDepthAnchors0, u.backDepthAnchors1.xy, u.backDepthAnchors1.zw, u.lightningParams.w, u.texSizes.xy
  );
}

fn emptyParallax(dp: DepthParams) -> ParallaxSample {
  return ParallaxSample(vec2f(0.5), 0.0, dp.subjectZ, 0.0, false, false);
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

// Curl of a scalar gradient-noise field. Differentiate the interpolation
// analytically so each flow sample only needs four lattice hashes. Quintic
// weights keep velocity and its first derivative continuous across cells.
fn atmosphereFlow(p: vec2f) -> vec2f {
  let cell = floor(p);
  let f = fract(p);
  let w = f * f * f * (f * (f * 6.0 - 15.0) + 10.0);
  let k = f * (f - 1.0);
  let dw = 30.0 * k * k;
  let a = hash22(cell) - 0.5;
  let b = hash22(cell + vec2f(1.0, 0.0)) - 0.5;
  let c = hash22(cell + vec2f(0.0, 1.0)) - 0.5;
  let d = hash22(cell + 1.0) - 0.5;
  let va = dot(a, f);
  let vb = dot(b, f - vec2f(1.0, 0.0));
  let vc = dot(c, f - vec2f(0.0, 1.0));
  let vd = dot(d, f - 1.0);
  let slope = mix(mix(a, b, w.x), mix(c, d, w.x), w.y)
    + dw * vec2f(mix(vb - va, vd - vc, w.y), mix(vc - va, vd - vb, w.x));
  return vec2f(slope.y, -slope.x);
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
  // Values above the normal sky range mark newly visible background. The
  // temporal pass also rejects history from a different surface this way.
  let sky = px.skyScene + select(0.0, 2.0, px.revealed);
  return vec4f(px.tuv.x - screenUv.x, px.tuv.y - screenUv.y, px.zScene, select(-1.0, sky, px.inside > 0.5));
}

fn unpackParallaxData(packed: vec4f, screenUv: vec2f, dp: DepthParams) -> ParallaxSample {
  let inside = select(0.0, 1.0, packed.w >= -0.5);
  let tuv = clamp(screenUv + packed.xy, vec2f(0.0), vec2f(1.0));
  let zScene = select(dp.subjectZ, packed.z, packed.z > 0.01);
  let revealed = packed.w > 1.5;
  return ParallaxSample(tuv, inside, zScene, max(0.0, packed.w - select(0.0, 2.0, revealed)), true, revealed);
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

fn gaussianProfile(x: f32) -> f32 {
  return exp(-x * x);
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

fn srgbToLinear(c: vec3f) -> vec3f {
  let lo = c / 12.92;
  let hi = pow(max((c + vec3f(0.055)) / 1.055, vec3f(0.0)), vec3f(2.4));
  return select(hi, lo, c <= vec3f(0.04045));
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

// Phase-compensated 5-tap contrast-adaptive cubic sharpening: restores sub-texel half-phase MTF contrast
// during slow 2.5D pans and orbits without over-sharpening integer-aligned texels or ringing on high-contrast edges.
fn sampleCrispStill(tex: texture_2d<f32>, uv: vec2f, texSize: vec2f, c: vec3f) -> vec3f {
  let safeSize = max(vec2f(64.0), texSize);
  let inv = vec2f(1.0) / safeSize;
  let f = fract(clamp(uv, vec2f(0.0), vec2f(1.0)) * safeSize - vec2f(0.5));
  let halfPhase = 4.0 * f * (vec2f(1.0) - f);
  let phaseBoost = clamp(0.62 * max(halfPhase.x, halfPhase.y) + 0.38 * (halfPhase.x * halfPhase.y), 0.0, 1.0);
  let n = textureSampleLevel(tex, texSampler, uv + vec2f(0.0, -inv.y), 0.0).rgb;
  let s = textureSampleLevel(tex, texSampler, uv + vec2f(0.0,  inv.y), 0.0).rgb;
  let w = textureSampleLevel(tex, texSampler, uv + vec2f(-inv.x, 0.0), 0.0).rgb;
  let e = textureSampleLevel(tex, texSampler, uv + vec2f( inv.x, 0.0), 0.0).rgb;
  let minC = min(c, min(min(n, s), min(w, e)));
  let maxC = max(c, max(max(n, s), max(w, e)));
  let amp = clamp(min(minC, vec3f(1.0) - maxC) / max(maxC, vec3f(1e-4)), vec3f(0.0), vec3f(1.0));
  let k = -mix(0.065, 0.195, phaseBoost) * sqrt(amp);
  return clamp((c + (n + s + w + e) * k) / (vec3f(1.0) + 4.0 * k), vec3f(0.0), vec3f(1.0));
}

fn unpackParallaxAt(pxTex: texture_2d<f32>, pixelPos: vec2f, uv: vec2f, dp: DepthParams) -> ParallaxSample {
  let pxDims = vec2i(textureDimensions(pxTex));
  let pxCoord = clamp(vec2i(pixelPos), vec2i(0), pxDims - vec2i(1));
  return unpackParallaxData(textureLoad(pxTex, pxCoord, 0), uv, dp);
}

const VOGEL12 = array<vec2f, 12>(
  vec2f( 0.204,  0.000), vec2f(-0.261,  0.241), vec2f( 0.039, -0.453), vec2f( 0.343,  0.425),
  vec2f(-0.608, -0.102), vec2f( 0.551, -0.384), vec2f(-0.176,  0.702), vec2f(-0.416, -0.641),
  vec2f( 0.799,  0.194), vec2f(-0.715,  0.506), vec2f( 0.289, -0.875), vec2f( 0.618,  0.745)
);

const VOGEL16 = array<vec2f, 16>(
  vec2f( 0.1768,  0.0000), vec2f(-0.2263,  0.2085), vec2f( 0.0338, -0.3924), vec2f( 0.2969,  0.3680),
  vec2f(-0.5266, -0.0884), vec2f( 0.4772, -0.3323), vec2f(-0.1522,  0.6078), vec2f(-0.3606, -0.5553),
  vec2f( 0.6920,  0.1683), vec2f(-0.6194,  0.4384), vec2f( 0.2504, -0.7576), vec2f( 0.5350,  0.6454),
  vec2f(-0.8712, -0.1920), vec2f( 0.8058, -0.4697), vec2f(-0.3375,  0.9037), vec2f(-0.5262, -0.8318)
);
`;

const WGSL_DEPTH_AND_GEOMETRY = /* wgsl */ `
// Direct normalized inverse depth in [0, 1] (0 = far/sky, 1 = nearest) in 1 FMA with zero divisions.
fn decodeNormInvDepthFast(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i) -> f32 {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  return dot(textureLoad(depthTex, c, 0).rg, RG8_DECODE);
}

fn decodeSkyFastDims(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i) -> f32 {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  return textureLoad(depthTex, c, 0).b;
}

// Edge-clamped 2x2 sub-texel heightfield decoder: smooth bilinear on continuous slopes (faces, walls, floors)
// to eliminate 1-texel staircase UV shimmer, snapping cleanly to discrete depth plateaus across silhouette cliffs.
fn decodeNormInvDepthSmooth(depthTex: texture_2d<f32>, uv: vec2f, dims: vec2i) -> f32 {
  let st = clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims) - vec2f(0.5);
  let base = floor(st);
  let f = clamp(st - base, vec2f(0.0), vec2f(1.0));
  let maxC = dims - vec2i(1);
  let i0 = clamp(vec2i(base), vec2i(0), maxC);
  let i1 = clamp(i0 + vec2i(1), vec2i(0), maxC);
  let d00 = dot(textureLoad(depthTex, i0, 0).rg, RG8_DECODE);
  let d10 = dot(textureLoad(depthTex, vec2i(i1.x, i0.y), 0).rg, RG8_DECODE);
  let d01 = dot(textureLoad(depthTex, vec2i(i0.x, i1.y), 0).rg, RG8_DECODE);
  let d11 = dot(textureLoad(depthTex, i1, 0).rg, RG8_DECODE);
  let qMin = min(min(d00, d10), min(d01, d11));
  let qMax = max(max(d00, d10), max(d01, d11));
  let bilin = mix(mix(d00, d10, f.x), mix(d01, d11, f.x), f.y);
  let nearTap = select(select(d00, d10, f.x >= 0.5), select(d01, d11, f.x >= 0.5), f.y >= 0.5);
  return mix(bilin, nearTap, smoothstep(0.030, 0.072, qMax - qMin));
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

// Virtual 3D camera eye offset in view-space meters so speculars and wet-surface Fresnel reflections
// glide naturally across 3D surface normals during 3D Look pointer motion and 3D camera orbits.
fn cameraEyePos3D(texSize: vec2f, dp: DepthParams, cam: vec4f, camOrbit: vec2f) -> vec3f {
  let ds = select(0.0, dp.depthStrength * dp.parallaxScale, dp.hasDepth > 0.5);
  if (ds <= 0.01) {
    return vec3f(0.0);
  }
  let orbitVec = clamp(u.pointerExtra.xy + camOrbit, vec2f(-1.35), vec2f(1.35)) - clamp(cam.xy * 16.0, vec2f(-0.65), vec2f(0.65));
  let pivotZ = max(0.6, dp.subjectZ);
  let maxDim = max(texSize.x, texSize.y);
  let fPx = max(16.0, dp.fPxNorm * maxDim);
  let eyeXy = orbitVec * vec2f(0.062, 0.052) * texSize * (pivotZ / fPx) * ds;
  let eyeZ = -(cam.z - 1.0) * pivotZ * 0.45 * ds;
  return vec3f(eyeXy, eyeZ);
}

// Hardware-bilinear sample of the one-time precomputed view-space normal (xyz) + 8-tap curvature AO (w).
fn sampleNormalAo(normalAoTex: texture_2d<f32>, uv: vec2f) -> vec4f {
  let s = textureSampleLevel(normalAoTex, texSampler, uv, 0.0);
  let rawN = vec3f(s.x * 2.0 - 1.0, s.y * 2.0 - 1.0, -max(0.001, s.z));
  let nLen = length(rawN);
  let n = select(vec3f(0.0, 0.0, -1.0), rawN / nLen, nLen > 1e-5);
  return vec4f(n, clamp(s.a, 0.72, 1.0));
}

// On newly revealed background behind a depth cliff, tuv lies inside the foreground silhouette
// in normalAoTex; return a clean camera-facing background normal instead of foreground face normals.
fn sampleSceneNormalAo(normalAoTex: texture_2d<f32>, uv: vec2f, revealed: bool) -> vec4f {
  if (revealed) {
    return vec4f(0.0, 0.0, -1.0, 1.0);
  }
  return sampleNormalAo(normalAoTex, uv);
}

// 16-step IGN-jittered 3D world-space contact-hardening cast shadow using pure MoGe-3 metric depth & normals.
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
  if (dot(normal, toLight / rayLen3D) < -0.18) {
    return 0.0;
  }
  let dDims = vec2i(textureDimensions(depthTex));
  let fDims = vec2f(dDims);
  let maxCoord = dDims - vec2i(1);
  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  let fPx = max(16.0, dp.fPxNorm * max(texSize.x, texSize.y));
  let projScale = vec2f(fPx) / max(vec2f(1.0), texSize);
  // Normal-offset origin prevents self-shadow acne on walls, faces, and sloped floors.
  let startP = pos + normal * max(0.020, pos.z * 0.018);
  let marchVec = select(toLight, (pos + toLight) - startP, isPointLight);
  let farDepthBase = select(
    smoothstep(max(7.5, dp.zP50 * 1.10), max(15.0, dp.zP90 * 0.90), pos.z),
    0.0,
    isPointLight
  );
  var maxOcc = 0.0;
  var accOcc = 0.0;
  var weightSum = 0.0;
  var prevBehind = 0.0;
  var prevTapZ = -1.0;

  for (var s: i32 = 1; s <= 16; s++) {
    // Quadratic step distribution: ultra-dense near receiver for razor-sharp contact shadows, wider near light for soft penumbra.
    let uRaw = (f32(s) - 0.35 + ign * 0.65) * (1.0 / 16.4);
    let frac = uRaw * (0.32 + 0.68 * uRaw);
    let sampleP = startP + marchVec * frac;
    let zRay = sampleP.z;
    if (zRay < 0.05) {
      if (marchVec.z <= 0.0) { break; }
      prevTapZ = -1.0;
      continue;
    }
    let sUv = sampleP.xy * (projScale / zRay) + vec2f(0.5);
    if (sUv.x < 0.0 || sUv.x > 1.0 || sUv.y < 0.0 || sUv.y > 1.0) {
      break;
    }

    let tapCoord = min(vec2i(sUv * fDims), maxCoord);
    let invZTap = dp.invMin + dot(textureLoad(depthTex, tapCoord, 0).rg, RG8_DECODE) * invSpan;
    let zTap = clamp(1.0 / max(invZTap, 1e-4), 0.1, 150.0);

    let behind = zRay - zTap;
    let bias = max(0.032, zTap * 0.028);
    // Contact-hardening penumbra: crisp near occluder, softly expanding with distance.
    let penumbra = max(0.09, zTap * (0.042 + 0.34 * frac));
    let maxThick = max(4.2, pos.z * 1.45);
    let thickFade = 1.0 - smoothstep(maxThick * 0.72, maxThick * 1.15, behind);
    let emitterFade = select(1.0, 1.0 - smoothstep(0.86, 0.99, frac), isPointLight);

    let continuousSurf = prevTapZ > 0.0 && abs(zTap - prevTapZ) < max(0.45, zTap * 0.32);
    let crossed = continuousSurf && prevBehind <= bias && behind > bias;
    var blocked = smoothstep(bias, bias + penumbra, behind) * thickFade * emitterFade;
    if (crossed) {
      blocked = max(blocked, emitterFade * 0.72 * smoothstep(bias, bias + penumbra * 0.60, behind));
    }
    blocked *= 1.0 - farDepthBase;
    let contactW = mix(1.0, 0.62, frac);
    maxOcc = max(maxOcc, blocked * contactW);
    accOcc += blocked * contactW;
    weightSum += contactW;
    prevBehind = behind;
    prevTapZ = zTap;
    if (maxOcc > 0.92 && s >= 5) {
      break;
    }
  }

  let meanOcc = accOcc / max(0.001, weightSum);
  let combinedOcc = clamp(maxOcc * 0.80 + meanOcc * 0.40, 0.0, 0.94);
  return 1.0 - combinedOcc;
}

// Map viewport UV into camera-transformed world UV (with subject-pivoted dolly framing, rotation, and steady pump-free 3D overscan).
fn cameraUv(uv: vec2f, cam: vec4f, angleRad: f32, aspect: f32, dp: DepthParams, camOrbit: vec2f) -> vec2f {
  let ds = select(0.0, dp.depthStrength * dp.parallaxScale, dp.hasDepth > 0.5);
  let totalOrbit = u.pointerExtra.xy + camOrbit;
  let orbitMag = clamp(length(totalOrbit), 0.0, 1.35);
  // Steady engagement envelope prevents V-bounce zoom pumping when the pointer crosses stage center (0, 0).
  let ptrParallaxEnv = select(0.0, clamp(u.pointerParams.z, 0.0, 1.0), u.pointerParams.w < 0.5 && ds > 0.01);
  let camOrbitEnv = smoothstep(0.0, 0.35, length(camOrbit)) * 0.85;
  let steadyEngage = max(max(ptrParallaxEnv, camOrbitEnv), orbitMag * 0.82);
  let orbitZoom = 1.0 + 0.0145 * steadyEngage * ds;
  let s = max(0.5, cam.z * orbitZoom);
  let dollyFactor = clamp((cam.z - 1.0) * 12.5 + steadyEngage * 0.45, 0.0, 1.0);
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
fn containScale(res: vec2f, texSize: vec2f) -> vec2f {
  let stageAspect = res.x / max(1.0, res.y);
  let texAspect = texSize.x / max(1.0, texSize.y);
  var scale = vec2f(1.0, 1.0);
  if (texAspect > stageAspect) {
    scale.y = stageAspect / texAspect;
  } else {
    scale.x = texAspect / stageAspect;
  }
  return scale;
}

fn containUvRaw(uv: vec2f, res: vec2f, texSize: vec2f) -> vec3f {
  let cuv = (uv - vec2f(0.5)) / containScale(res, texSize) + vec2f(0.5);
  let inside = select(0.0, 1.0, cuv.x >= 0.0 && cuv.x <= 1.0 && cuv.y >= 0.0 && cuv.y <= 1.0);
  return vec3f(cuv, inside);
}

fn containUv(uv: vec2f, res: vec2f, texSize: vec2f) -> vec3f {
  let raw = containUvRaw(uv, res, texSize);
  return vec3f(mirrorClampUv(raw.xy), raw.z);
}

// Displacement per unit of normalized inverse depth, in source-image UV.
// The ray marcher and atmospheric planes share this camera and travel limit.
fn viewDisplacement(baseUv: vec2f, res: vec2f, texSize: vec2f, dp: DepthParams, cam: vec4f, camOrbit: vec2f) -> vec2f {
  let strength = dp.depthStrength * dp.parallaxScale;
  let texAspect = clamp(texSize.x / max(1.0, texSize.y), 0.56, 2.40);
  let aspectIso = vec2f(1.0, clamp(sqrt(texAspect / 1.7778) * 1.08, 0.82, 1.28));
  let focalGain = clamp(1.08 / max(0.55, dp.fPxNorm), 0.80, 1.24);
  let orbitVec = clamp(u.pointerExtra.xy + camOrbit, vec2f(-1.35), vec2f(1.35));
  let orbitPan = orbitVec * vec2f(0.0178, 0.0158) * aspectIso * focalGain;
  let camPan = clamp(-cam.xy * 0.46, vec2f(-0.0115), vec2f(0.0115));
  let radial = (baseUv - dp.subjectUv) * ((cam.z - 1.0) * 0.34);
  let shift = (camPan + orbitPan - radial) * strength;
  let maxDim = max(res.x, res.y);
  let maxShift = clamp(35.0 / max(640.0, maxDim), 0.0170, 0.0265) * strength;
  let len = length(shift);
  return select(vec2f(0.0), shift * min(1.0, maxShift / max(len, 1e-6)), len > 0.00025);
}

fn depthPivot(dp: DepthParams) -> f32 {
  let invPivot = 1.0 / max(dp.subjectZ, 0.25);
  return clamp((invPivot - dp.invMin) / max(1e-4, dp.invMax - dp.invMin), 0.12, 0.88);
}

// Layered Depth (LDI) 2.5D parallax: crisp front-to-back surface intersection with tight depth-cliff
// disocclusion projecting cleanly onto the native-resolution GPU background layer (zero rubber-sheet cliffs).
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
  let viewShift = viewDisplacement(baseUv, res, texSize, dp, cam, camOrbit);
  let clampedLen = length(viewShift);
  if (clampedLen <= 0.00025) {
    return ParallaxHit(baseUv, baseUv, rawBase.z, 0.0, 0.0);
  }
  let rayDir = viewShift / max(1e-6, clampedLen);
  let texel = vec2f(1.0) / max(vec2f(64.0), texSize);
  let texelStep = length(rayDir * texel);
  let shiftPx = clampedLen / max(1e-6, texelStep);

  let dDims = vec2i(textureDimensions(depthTex));
  let dPivot = depthPivot(dp);

  // 1) Front-to-back adaptive intersection (8..16 steps) + 3-step binary refinement + secant polish.
  let nSteps = clamp(i32(ceil(shiftPx * 0.75)), 8, 16);
  let invSteps = 1.0 / f32(nSteps);
  var prevD = 1.0;
  var prevSurfD = decodeNormInvDepthFast(depthTex, mirrorClampUv(baseUv + viewShift * (1.0 - dPivot)), dDims);
  var hit = prevSurfD >= prevD;
  var hiD = prevD;
  var loD = 0.0;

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
        break;
      }
      if (prevSurfD > curD + 0.002) {
        let wedgeD = prevSurfD;
        let wedgeUv = mirrorClampUv(baseUv + viewShift * (wedgeD - dPivot));
        if (decodeNormInvDepthSmooth(depthTex, wedgeUv, dDims) >= wedgeD - 0.008) {
          hit = true;
          hiD = prevD;
          loD = wedgeD;
          break;
        }
      }
      prevD = curD;
      prevSurfD = curSurfD;
    }
  }

  var finalD = 0.0;
  if (hit) {
    var aD = hiD;
    var bD = loD;
    // Use crisp nearest-texel depth in binary search so vertical depth cliffs NEVER turn into 45-degree ramps!
    var aErr = min(-1e-4, decodeNormInvDepthFast(depthTex, mirrorClampUv(baseUv + viewShift * (aD - dPivot)), dDims) - aD);
    var bErr = max(0.0, decodeNormInvDepthFast(depthTex, mirrorClampUv(baseUv + viewShift * (bD - dPivot)), dDims) - bD);
    for (var r: i32 = 0; r < 4; r++) {
      let midD = 0.5 * (aD + bD);
      let midErr = decodeNormInvDepthFast(depthTex, mirrorClampUv(baseUv + viewShift * (midD - dPivot)), dDims) - midD;
      if (midErr >= 0.0) { bD = midD; bErr = midErr; } else { aD = midD; aErr = midErr; }
    }
    finalD = bD;
  }
  let pUv = mirrorClampUv(baseUv + viewShift * (finalD - dPivot));

  // 2) Exact phantom-wall & disocclusion rejection:
  // Check nearest-texel depth spread around pUv (both along rayDir and ±1.5px X/Y).
  // Any ray that intersects the vertical wall of a depth cliff (finalD below the foreground crest) is strictly
  // rejected and projected onto the clean native-res LDI background layer (zero double-finger / hair ghosting!).
  let dHit = decodeNormInvDepthFast(depthTex, pUv, dDims);
  let stepTight = rayDir * max(texelStep * 1.5, clampedLen * 0.06);
  let stepNear = rayDir * max(texelStep * 3.5, clampedLen * 0.16);
  let stepWide = rayDir * max(texelStep * 6.5, clampedLen * 0.30);
  let dBehind1 = decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv + stepTight), dDims);
  let dBehind2 = decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv + stepNear), dDims);
  let dBehind3 = decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv + stepWide), dDims);
  let dAhead1 = decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - stepTight), dDims);
  let dAhead2 = decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - stepNear), dDims);
  let dAhead3 = decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - stepWide), dDims);
  // Cross-axis check catches grazing silhouettes (e.g., vertical pointing finger during vertical pan_up!).
  let ortho = vec2f(-rayDir.y, rayDir.x) * (texelStep * 1.8);
  let dOrthoP = decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv + ortho), dDims);
  let dOrthoN = decodeNormInvDepthFast(depthTex, mirrorClampUv(pUv - ortho), dDims);

  let dNear = max(max(dHit, max(dAhead1, max(dAhead2, dAhead3))), max(dOrthoP, dOrthoN));
  let dFar = min(min(dHit, min(dBehind1, min(dBehind2, dBehind3))), min(dOrthoP, dOrthoN));
  let cliff = dNear - dFar;
  let gapPx = (clampedLen * max(0.0, cliff)) / max(1e-6, texelStep);

  // Fast exit for continuous surfaces (no cliff crossed -> 100% crisp native still pixels).
  if (cliff < 0.045 || gapPx < 0.65) {
    return ParallaxHit(pUv, pUv, rawBase.z, 0.0, dHit);
  }

  // Reject any phantom cliff-wall hit (finalD below the foreground crest) or retreating silhouette fringe.
  let belowCrest = dNear - finalD;
  let wallHit = smoothstep(0.012, 0.042, belowCrest) * smoothstep(0.045, 0.100, cliff);
  let fringeHit = smoothstep(0.045, 0.105, max(dAhead1, dAhead2) - dHit) * smoothstep(0.9, 2.4, gapPx);
  let disocc = clamp(max(wallHit, fringeHit) * smoothstep(0.65, 1.8, gapPx), 0.0, 1.0);
  if (disocc <= 0.001) {
    return ParallaxHit(pUv, pUv, rawBase.z, 0.0, dHit);
  }

  // 3) Project strictly onto the clean native-res LDI background layer using far-side depth only.
  var dBg = dFar;
  var bgUv = mirrorClampUv(baseUv + viewShift * (dBg - dPivot));
  var bgProbe = textureSampleLevel(bgTex, texSampler, bgUv, 0.0);
  var bgValid = bgProbe.a > 0.006;
  if (bgValid) {
    let dBgTex = clamp((bgProbe.a * 255.0 - 2.0) * (1.0 / 253.0), 0.0, 1.0);
    if (dBgTex < dNear - 0.035) {
      dBg = dBgTex;
      bgUv = mirrorClampUv(baseUv + viewShift * (dBg - dPivot));
    } else {
      bgValid = false;
    }
  }
  if (!bgValid) {
    // Walk outward toward the visible far side so disoccluded gaps NEVER fall back to foreground pixels in tex!
    let stride = rayDir * max(texelStep * 4.0, clampedLen * 0.25);
    for (var k: i32 = 1; k <= 5; k++) {
      let candUv = mirrorClampUv(bgUv + stride * f32(k));
      let cand = textureSampleLevel(bgTex, texSampler, candUv, 0.0);
      if (cand.a > 0.006) {
        let dCand = clamp((cand.a * 255.0 - 2.0) * (1.0 / 253.0), 0.0, 1.0);
        if (dCand < dNear - 0.035) {
          dBg = dCand;
          bgUv = candUv;
          break;
        }
      }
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
  let isRevealed = hit.disocc > 0.25;
  let effUv = select(hit.tuv, hit.bgUv, isRevealed);
  var zScene = dp.subjectZ;
  var skyScene = 0.0;
  if (hit.inside > 0.5 && dp.hasDepth > 0.5 && dp.depthStrength > 0.01) {
    let tap = decodeDepthFast(depthTex, hit.tuv, dp);
    zScene = tap.x;
    skyScene = tap.y;
    if (hit.disocc > 0.001) {
      let invSpan = max(1e-4, dp.invMax - dp.invMin);
      let zBg = clamp(1.0 / max(dp.invMin + hit.dBg * invSpan, 1e-4), 0.1, 150.0);
      zScene = mix(zScene, zBg, smoothstep(0.15, 0.65, hit.disocc));
    }
  }
  return ParallaxSample(effUv, hit.inside, zScene, skyScene, true, isRevealed);
}

// Project a particle/fog plane at metric depth planeZ with true 1:1 3D camera + pointer parallax coupled to scene geometry.
fn planeParallaxUv(worldUv: vec2f, cam: vec4f, planeZ: f32, dp: DepthParams, camOrbit: vec2f) -> vec2f {
  let ptrShift = clamp(u.pointerExtra.xy + camOrbit, vec2f(-1.35), vec2f(1.35));
  if (dp.hasDepth <= 0.5 || dp.depthStrength <= 0.01) {
    return worldUv + ptrShift * (0.012 * dp.parallaxScale);
  }
  if (dp.depthStrength * dp.parallaxScale <= 0.01) { return worldUv; }
  let res = u.timeParams.xy;
  let size = max(dp.texSize, vec2f(1.0));
  let scale = containScale(res, size);
  let baseUv = (worldUv - vec2f(0.5)) / scale + vec2f(0.5);
  let d = (1.0 / max(planeZ, 0.1) - dp.invMin) / max(1e-4, dp.invMax - dp.invMin);
  let shift = viewDisplacement(baseUv, res, size, dp, cam, camOrbit);
  return worldUv + shift * scale * clamp(d - depthPivot(dp), -1.0, 1.45);
}

// Continuous thin-lens CoC curve: soft C1 toe out of the focal deadzone into a proportional ramp
// so intermediate depth planes retain distinct gradual softness instead of clipping to max blur.
fn opticalCocCurve(invDiff: f32, focalDeadzone: f32, invSpread: f32) -> f32 {
  let raw = clamp((invDiff - focalDeadzone) / max(invSpread, 1e-4), 0.0, 1.0);
  return raw * smoothstep(0.0, 0.25, raw);
}

// Preserve the apparent aperture through UHD, bounding the footprint above 4K.
fn lensResolutionScale(res: vec2f) -> f32 {
  return clamp(max(res.x, res.y) / 960.0, 0.70, 4.0);
}

// Shared diopter-linear thin-lens Circle-of-Confusion calculator -> vec4f(coc, invF, focalDeadzone, invSpread).
fn computeOpticalCoc(zDepth: f32, dp: DepthParams, camBlur: f32) -> vec4f {
  let blurAmt = clamp(camBlur, 0.0, 1.0);
  let baseFocusZ = max(0.15, select(dp.subjectZ, dp.focusZ, dp.focusZ > 0.0));
  let invF = mix(1.0 / baseFocusZ, 1.0 / max(0.15, dp.rackStartZ), blurAmt);
  let invRange = max(0.0, dp.invMax - dp.invMin);
  let sceneDofGain = smoothstep(0.045, 0.18, invRange);
  // A close outlier in the depth map should not flatten the entire focus pull.
  let sceneSpan = 1.0 / max(0.15, dp.zP10) - 1.0 / max(0.15, dp.zP90);
  let lensSpan = clamp(sceneSpan, invRange * 0.25, invRange);
  let focalDeadzone = clamp(lensSpan * 0.065, 0.009, 0.045);
  let invSpread = clamp(lensSpan * 0.86, 0.125, 0.72);
  let invC = 1.0 / max(zDepth, 0.1);
  let coc = opticalCocCurve(abs(invC - invF), focalDeadzone, invSpread) * dp.depthStrength * sceneDofGain;
  return vec4f(coc, invF, focalDeadzone, invSpread);
}

// Compute out-of-focus bokeh expansion factor (1.0..1.75) for particles on planeZ relative to active focus depth.
fn planeBokehScale(planeZ: f32, dp: DepthParams, camBlur: f32) -> f32 {
  if (dp.hasDepth <= 0.5 || dp.depthStrength <= 0.01) {
    return 1.0;
  }
  return 1.0 + 0.75 * computeOpticalCoc(planeZ, dp, camBlur).x;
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

// Positive slope means the air moves left as it falls. Share the gust
// between drops, flakes and the upwind visibility probes.
fn windSlope(t: f32, seed: f32) -> f32 {
  return 0.24 + 0.078 * sin(t * 0.71 + seed * 2.13) + 0.034 * sin(t * 1.37 + seed);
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
  needContours: bool,
  wind: f32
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
    let mHere = textureSampleLevel(maskTex, texSampler, dTuv, 0.0).r;
    let mBelow = textureSampleLevel(maskTex, texSampler, clamp(dTuv + vec2f(0.0, 0.014), vec2f(0.0), vec2f(1.0)), 0.0).r;
    topEdge = max(topEdge, smoothstep(0.22, 0.72, mBelow) * (1.0 - smoothstep(0.14, 0.52, mHere)) * 0.85);
  }

  if (needContours && useD) {
    let dDims = vec2i(textureDimensions(depthTex));
    let zUp1 = decodeDepthFastDims(depthTex, clamp(dTuv - vec2f(0.0, 0.012), vec2f(0.0), vec2f(1.0)), dDims, dp).x;
    let zUp2 = decodeDepthFastDims(depthTex, clamp(dTuv - vec2f(0.0, 0.026), vec2f(0.0), vec2f(1.0)), dDims, dp).x;
    let cliff = smoothstep(1.25, 1.85, max(zUp1, zUp2) / max(0.25, zOcc)) * (1.0 - smoothstep(0.30, 0.75, sky));
    topEdge = max(topEdge, cliff * (1.0 - openCov));
    let upwind = vec2f(wind * f32(dDims.y) / f32(dDims.x), -1.0);
    for (var i = 1; i <= 3; i++) {
      let probe = dTuv + upwind * (0.042 * f32(i));
      if (probe.y <= 0.0 || probe.x >= 1.0) { break; }
      let roof = decodeDepthFastDims(depthTex, probe, dDims, dp);
      let block = invSmooth(0.36, 0.80, roof.x / max(0.25, zOcc)) * (1.0 - roof.y);
      sheltered = max(sheltered, block * (1.0 - 0.09 * f32(i)));
    }
    sheltered *= dp.depthStrength * (1.0 - openCov);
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
  let ring1 = gaussianProfile((distW - radius) / 0.044);
  let ring2 = gaussianProfile((distW - radius * 0.54) / 0.036) * 0.50;
  let fade = smoothstep(0.0, 0.08, cycle) * (1.0 - smoothstep(0.42, 0.95, cycle));
  let crown = invSmooth(0.0, 0.11, distW) * smoothstep(0.0, 0.05, cycle) * (1.0 - smoothstep(0.14, 0.34, cycle)) * 0.84;
  return ((ring1 + ring2) * fade * 0.86 + crown) * (0.50 + 0.50 * rnd.y);
}

fn rainFloorSplash3D(worldXZ: vec2f, t: f32, zScene: f32, dp: DepthParams) -> f32 {
  // Keep nearby rings small even when the focus subject is far away.
  let unitScale = clamp(5.6 / max(0.8, dp.subjectZ * 0.65), 2.8, 4.5);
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
  res: vec2f,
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
  let gust = windSlope(t, u.mixParams.y) + slantAmt - 0.24;
  let slant = vec2f(uv.x + uv.y * gust * res.y / res.x, uv.y);
  let st = slant * scale + vec2f(0.0, -t * speed);
  let id = floor(st);
  let f = fract(st);
  let rnd = hash21(id);
  if (rnd < densityThresh) { return 0.0; }
  let x = fract(rnd * 17.31) * 0.66 + 0.17;
  let dx = abs(f.x - x);
  // Filter in cell space so distant drops cover fractions of a pixel
  // instead of breaking into bright dots as they move across columns.
  let pixel = scale / res;
  let width = 0.038 * mix(1.0, bokeh, 0.72);
  let halfW = min(0.17, sqrt(width * width + pixel.x * pixel.x * 0.90));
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
  let crossProfile = invSmooth(0.0, halfW, dx) * (width / halfW);
  let uAlong = clamp((f.y - yStart) / max(0.05, len), 0.0, 1.0);
  let tip = clamp(pixel.y, 0.04, 0.16);
  let inSpan = smoothstep(yStart, yStart + max(tip, len * 0.28), f.y)
    * invSmooth(yStart + len - tip, yStart + len + 0.02, f.y);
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
            let rim = gaussianProfile((d - r * 0.82) / max(0.025, r * 0.28 * bokeh)) * 0.78;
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

fn volumeDistortion(auv: vec2f, t: f32, zOcc: f32, dp: DepthParams, useD: bool) -> vec2f {
  let depthWeight = select(1.0, clamp((zOcc - dp.zP10) / max(2.0, dp.zP90 - dp.zP10), 0.15, 1.0), useD);
  let n = fbm2(auv * 3.5 + vec2f(t * 0.14, -t * 0.18)) - 0.47;
  return vec2f(n * 0.0008, n * 0.0005) * smoothstep(0.22, 0.65, depthWeight);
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
    let r0 = rainLayerDepth(uv0, u.timeParams.xy, t, vec2f(15.0 * aspect * ps, 4.8 * ps), 5.4 / sqrt(ps), 0.27, 0.84, 1.25, strata.z0 * 0.72, strata.z0 * 1.12, strata.zTest, dp, useD);
    offset += vec2f(-0.0024, 0.0038) * (r0 * 0.75);
  } else if (atmo == 3u || atmo == 7u) {
    offset += volumeDistortion(auv, t, zOcc, dp, useD);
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

  if (atmo == 12u) {
    let depthWeight = select(
      0.42 + 0.58 * smoothstep(0.12, 0.96, sceneUv.y),
      mix(0.26, 1.18, smoothstep(dp.zP10 * 0.85, max(dp.zP10 + 2.0, dp.zP90 * 0.85), zOcc)),
      useD
    );
    let riseA = fbm2(auv * vec2f(6.4, 4.2) + vec2f(sin(t * 1.15) * 0.18, t * 1.65)) - 0.47;
    let riseB = fbm2(auv * vec2f(13.5, 9.0) + vec2f(-cos(t * 1.75) * 0.14, t * 2.85)) - 0.47;
    let shimmer = (riseA * 0.68 + riseB * 0.32) * depthWeight;
    offset += vec2f(shimmer * 0.0038, riseB * depthWeight * 0.0026);
    ca = max(ca, abs(shimmer) * 0.0032);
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

// Blend fine and coarse grain. Keep the exposure constant for each film frame.
fn filmGrain(pixel: vec2f, t: f32) -> f32 {
  let frame = floor(t * 24.0);
  let offset = floor(fract(frame * vec2f(0.618034, 0.414214)) * 1024.0);
  let fine = hash21(floor(pixel) + offset);
  let coarse = hash21(floor(pixel * 0.5) + offset.yx + 37.0);
  return (fine - 0.5) * 0.72 + (coarse - 0.5) * 0.38;
}

// The vertical phase of projected waves grows as 1 / distance to
// the horizon. Fade frequencies that no longer fit within a pixel.
fn waterWaveGain(perspV: f32, height: f32) -> vec2f {
  let phaseStep = vec2f(15.0, 28.0) * (perspV * perspV / height);
  return 1.0 - smoothstep(vec2f(1.4), vec2f(3.14), phaseStep);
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
  if (atmo == 9u && hasDepth) {
    let depthSpan = max(2.5, mix(dp.zP50, dp.zP90, 0.55) - dp.zP10);
    let optDepth = clamp(max(0.0, zScene - dp.zP10) / depthSpan, 0.0, 2.2);
    let transmittance = exp(-vec3f(0.55, 0.19, 0.07) * optDepth);
    let rawInscatter = vec3f(0.03, 0.26, 0.40) * (vec3f(1.0) - transmittance) * 0.55;
    let inscatter = select(rawInscatter, srgbToLinear(rawInscatter), isLinear);
    rgb = mix(rgb, rgb * transmittance + inscatter, dp.depthStrength * 0.78 * w);
  }
  if (light == 4u) {
    let lin = select(srgbToLinear(rgb), max(rgb, vec3f(0.0)), isLinear);
    let luma = sqrt(dot(min(lin, vec3f(1.0)), vec3f(0.2126, 0.7152, 0.0722)));
    let hiKeep = smoothstep(0.62, 0.94, luma);
    let coolMul = mix(vec3f(0.76, 0.88, 1.12), vec3f(1.0), hiKeep * 0.80);
    let graded = lin * mix(vec3f(1.0), coolMul, 0.55 * w);
    rgb = select(linearToSrgb(graded), graded, isLinear);
  } else if (light == 7u) {
    let baseSrgb = select(rgb, linearToSrgb(min(max(rgb, vec3f(0.0)), vec3f(1.0))), isLinear);
    let luma = dot(baseSrgb, vec3f(0.299, 0.587, 0.114));
    let midWeight = 0.35 + 2.6 * luma * (1.0 - luma);
    let g = filmGrain(uv * res, t);
    let grained = clamp(baseSrgb + vec3f(g * 0.11 * midWeight * w), vec3f(0.0), vec3f(1.0));
    if (isLinear) {
      rgb = srgbToLinear(grained) + max(rgb - vec3f(1.0), vec3f(0.0));
    } else {
      rgb = grained;
    }
  } else if (light == 13u) {
    let lin = select(srgbToLinear(rgb), max(rgb, vec3f(0.0)), isLinear);
    let luma = dot(lin, vec3f(0.2126, 0.7152, 0.0722));
    let styleLevel = select(0, i32(round(u.lightStyleParams.x)), u.lightStyleParams.w > 0.5);
    let desatAmt = select(0.58, select(0.40, select(0.74, 0.50, styleLevel == 3), styleLevel == 2), styleLevel == 1);
    let bleached = mix(lin, vec3f(luma), desatAmt);
    // Soft analog print S-curve with lifted blacks and gentle highlight shoulder
    let lifted = bleached + vec3f(0.016) * (1.0 - clamp(luma, 0.0, 1.0));
    let rolled = (lifted / (lifted + vec3f(0.16))) * 1.16;
    let tintSrgb = select(vec3f(1.0, 0.87, 0.70), u.lightColorParams.xyz, u.lightColorParams.w > 0.5);
    let tintLin = srgbToLinear(clamp(tintSrgb, vec3f(0.05), vec3f(1.0)));
    let warmTone = normalize(tintLin + vec3f(0.25)) * 1.62;
    let shadowTone = mix(vec3f(0.95, 0.90, 0.83), warmTone, 0.35);
    let splitTone = mix(shadowTone, warmTone, smoothstep(0.08, 0.72, luma));
    let graded = mix(lin, rolled * splitTone, 0.86 * w);
    rgb = select(linearToSrgb(clamp(graded, vec3f(0.0), vec3f(1.0))), max(graded, vec3f(0.0)), isLinear);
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

// 8-step depth-occluded 3D volumetric atmospheric scattering along the view ray around a 3D light.
fn sampleVolumetricScatter3D(
  eyePos: vec3f,
  surfPos: vec3f,
  lightPos: vec3f,
  reach: f32,
  ign: f32
) -> f32 {
  let ray = surfPos - eyePos;
  let rayLen = min(length(ray), max(reach * 2.4, 8.0));
  if (rayLen < 0.12) {
    return 0.0;
  }
  let rDir = ray / max(length(ray), 1e-4);
  var scatter = 0.0;
  let sigma = max(0.55, reach * 0.55);
  for (var s: i32 = 0; s < 8; s++) {
    let f = (f32(s) + 0.15 + ign * 0.75) * (1.0 / 8.0);
    let p = eyePos + rDir * (rayLen * f);
    let dL = length(p - lightPos);
    let air = exp(-dL / sigma) / (1.0 + dL * dL * 0.35);
    scatter += air;
  }
  return clamp((scatter / 8.0) * min(1.0, rayLen / max(1.0, reach * 0.85)), 0.0, 1.0);
}

fn evalPointLight3D(
  depthTex: texture_2d<f32>,
  pos: vec3f,
  normal: vec3f,
  lightPos: vec3f,
  eyePos: vec3f,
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
  let viewDir = normalize(eyePos - pos);
  let halfVec = normalize(lDir + viewDir);
  let rawDot = dot(normal, lDir);
  let ndotl = max(0.0, rawDot);
  let ndotv = max(0.001, dot(normal, viewDir));
  let ndoth = max(0.0, dot(normal, halfVec));
  let wrapNdotL = clamp((rawDot + wrapBias) / (1.0 + wrapBias), 0.0, 1.0);
  // GGX microfacet specular + Schlick Fresnel driven by MoGe-3 surface normals.
  let rough = clamp(sqrt(2.0 / max(4.0, specPow + 2.0)), 0.14, 0.72);
  let a2 = rough * rough * rough * rough;
  let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
  let ggxD = a2 / max(1e-4, 3.14159265 * denom * denom);
  let fresnel = 0.04 + 0.96 * pow(clamp(1.0 - max(0.0, dot(halfVec, viewDir)), 0.0, 1.0), 5.0);
  let spec = min(2.4, ggxD * fresnel * ndotl * 0.42) * specGain;
  let falloff = exp(-dist3D / falloffDist);
  let shadow = select(
    1.0,
    sampleSoftShadow(depthTex, pos, normal, toLight, texSize, dp, ign, false, true),
    falloff > 0.015 && skyEff < 0.94
  );
  // Physically-grounded Fresnel grazing rim light tracing 3D normal silhouettes.
  let grazing = pow(clamp(1.0 - ndotv, 0.0, 1.0), 2.8);
  let rim = grazing * max(0.0, rawDot + 0.40) * falloff * shadow;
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
  let aspect = res.x / max(1.0, res.y);
  let ptrUv = u.pointerParams.xy;
  let dist2D = length((screenUv - ptrUv) * vec2f(aspect, 1.0));
  let ds = select(0.0, dp.depthStrength, dp.hasDepth > 0.5);
  // Manual 3D light type (0=warm lamp, 1=sun, 2=moon, 3=spotlight, 4=fire) & strength (0.15..1.0, default 0.55).
  let ptrLightType = select(0, i32(round(u.lightStyleParams.x)), u.lightStyleParams.w > 0.5);
  let ptrStrength = select(0.55, clamp(u.lightStyleParams.y, 0.15, 1.0), u.lightStyleParams.w > 0.5);
  let tSec = u.timeParams.z;
  var rgb = linearToSrgb(tonemapHdr(rgb_in));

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
      // Pure MoGe-3 depth & normal 3D surface geometry (no SAM depth snapping distortion).
      let pos = unprojectPos(dTuv, zScene, texSize, dp.fPxNorm);
      let nAo = sampleSceneNormalAo(normalAoTex, dTuv, px.revealed);
      let normal = nAo.xyz;
      let ao = nAo.w;
      let wetBoost = select(0.0, clamp(-normal.y * 0.75 + 0.25, 0.0, 1.0), u.effectIds.x == 1u);
      let ign = interleavedGradientNoise(screenUv * res);
      let eyePos = cameraEyePos3D(texSize, dp, cam, camOrbit);
      let origLuma = dot(rgb, vec3f(0.299, 0.587, 0.114));
      let hiKeep = smoothstep(0.72, 0.96, origLuma);
      let amt = probeAmt * ds * ptrStrength;

      if (ptrLightType == 1 || ptrLightType == 2) {
        // Directional Sun (1) or Moon (2): parallel rays steered by cursor with hemisphere shading & uniform cast shadows.
        let isMoon = ptrLightType == 2;
        let elev = clamp(1.0 - ptrUv.y * 1.15, 0.06, 0.96);
        let dirVec = normalize(vec3f((ptrUv.x - 0.5) * 2.35, -elev, -0.44));
        let ndotl = max(0.0, dot(normal, dirVec));
        let wrapN = clamp((dot(normal, dirVec) + 0.22) / 1.22, 0.0, 1.0);
        let upHemi = clamp(-normal.y * 0.65 + 0.35, 0.0, 1.0);
        let shadowReach = min(max(dp.zP50 * 1.15, 4.5), 10.5);
        let castShadow = select(
          1.0,
          sampleSoftShadow(depthTex, pos, normal, dirVec * shadowReach, texSize, dp, ign, false, false),
          px.skyScene < 0.94
        );
        let viewDir = normalize(eyePos - pos);
        let halfVec = normalize(dirVec + viewDir);
        let ndoth = max(0.0, dot(normal, halfVec));
        let ndotv = max(0.001, dot(normal, viewDir));
        let rough = mix(0.32, 0.18, wetBoost);
        let a2 = rough * rough * rough * rough;
        let denom = ndoth * ndoth * (a2 - 1.0) + 1.0;
        let ggxD = a2 / max(1e-4, 3.14159265 * denom * denom);
        let fresnel = 0.04 + 0.96 * pow(clamp(1.0 - max(0.0, dot(halfVec, viewDir)), 0.0, 1.0), 5.0);
        let spec = min(2.0, ggxD * fresnel * ndotl * 0.45) * mix(0.36, 0.72, wetBoost);
        let rim = pow(clamp(1.0 - ndotv, 0.0, 1.0), 2.8) * (0.25 + 0.75 * castShadow);
        let sunWarm = mix(vec3f(1.06, 0.78, 0.48), vec3f(1.04, 0.98, 0.88), smoothstep(0.15, 0.75, elev));
        let keyCol = select(sunWarm, vec3f(0.72, 0.86, 1.10), isMoon);
        let shadowCol = select(vec3f(0.46, 0.50, 0.60), vec3f(0.32, 0.39, 0.56), isMoon);
        let bounceCol = select(vec3f(0.92, 0.88, 0.84), vec3f(0.68, 0.76, 0.90), isMoon);
        let totalShade = clamp((1.0 - castShadow) * (1.0 - px.skyScene) * 0.72 + (1.0 - wrapN) * 0.32 + (1.0 - ao) * 0.45, 0.0, 0.72);
        let hemiFill = mix(bounceCol, vec3f(1.0), upHemi);
        let shadeMul = mix(vec3f(1.0), hemiFill * mix(vec3f(1.0), shadowCol, totalShade), clamp(amt * 0.78, 0.0, 0.78));
        let baseLit = rgb * mix(shadeMul, vec3f(1.0), hiKeep * 0.65);
        let direct = (0.12 + 0.88 * ndotl) * castShadow * ao * (1.0 - px.skyScene * 0.72);
        let relit = baseLit + (rgb + vec3f(0.03)) * keyCol * ((direct * select(0.92, 0.76, isMoon) + rim * select(0.24, 0.36, isMoon)) * amt);
        let specCol = mix(keyCol, vec3f(1.0), 0.45) * (spec * castShadow * amt);
        let skyHalo = keyCol * (invSmooth(0.0, 0.36, dist2D) * 0.09 * amt * (0.35 + 0.65 * px.skyScene));
        let outRgb = clamp(max(baseLit, softClipKnee(relit + specCol + skyHalo, 0.90)), vec3f(0.0), vec3f(1.0));
        return srgbToLinear(outRgb);
      }

      let ptrTexUv = containUv(cameraUv(ptrUv, cam, angleRad, aspect, dp, camOrbit), res, texSize).xy;
      let sampledPtrZ = decodeDepthFast(depthTex, ptrTexUv, dp).x;
      let rawPtrZ = select(sampledPtrZ, u.pointerExtra.z, u.pointerExtra.z > 0.08);
      let isSpot = ptrLightType == 3;
      let isFire = ptrLightType == 4;
      let flicker = select(1.0, 0.88 + 0.08 * sin(tSec * 11.3) + 0.04 * sin(tSec * 23.7 + 1.1), isFire);
      let pullMul = select(0.18, 0.24, isSpot);
      let lightZ = max(0.28, rawPtrZ - max(0.28, rawPtrZ * pullMul));
      let targetPos = unprojectPos(ptrTexUv, max(0.28, rawPtrZ), texSize, dp.fPxNorm);
      let pointPos = unprojectPos(ptrTexUv, lightZ, texSize, dp.fPxNorm);
      let spotPos = targetPos + vec3f((ptrUv.x - 0.5) * 0.45, -max(0.85, rawPtrZ * 0.34), -max(0.75, rawPtrZ * 0.30));
      let lightPos = select(pointPos, spotPos, isSpot);
      let reach = max(1.3, dp.zP50 * select(select(0.68, 0.52, isFire), 0.92, isSpot));
      let pl = evalPointLight3D(
        depthTex, pos, normal, lightPos, eyePos, texSize, dp, ign, hasSceneSeg, px.skyScene,
        reach, 0.18, mix(22.0, 44.0, wetBoost), mix(0.32, 0.64, wetBoost)
      );
      var cone = 1.0;
      if (isSpot) {
        let spotAxis = normalize(targetPos - spotPos);
        let toFrag = normalize(pos - spotPos);
        cone = smoothstep(0.82, 0.955, dot(toFrag, spotAxis));
      }

      // True cast shadows (behind SAM segments & depth occluders) + attached self-shadows (surfaces facing away from light).
      let effFalloff = pl.falloff * cone;
      let castShadow = (1.0 - pl.shadow) * smoothstep(0.01, 0.24, effFalloff + 0.12);
      let attachedShadow = (1.0 - pl.wrapNdotL) * smoothstep(0.06, 0.70, effFalloff) * 0.40;
      let totalShade = clamp(castShadow * 0.92 + attachedShadow * (0.45 + 0.55 * pl.shadow) + (1.0 - ao) * 0.60, 0.0, 0.88);

      let irradiance = (0.14 + 0.86 * pl.ndotl) * effFalloff * pl.shadow * ao * flicker;
      let farDim = select(vec3f(0.66, 0.70, 0.79), vec3f(0.50, 0.54, 0.66), isSpot);
      let farAmbient = mix(farDim, vec3f(1.0), clamp(effFalloff * 1.35, 0.0, 1.0));
      let shadowTint = mix(vec3f(1.0), vec3f(0.26, 0.30, 0.40), totalShade);
      let ambMix = clamp(amt * select(0.76, 0.92, isSpot), 0.0, 0.80);
      let baseLit = rgb * mix(vec3f(1.0), mix(farAmbient * shadowTint, vec3f(1.0), hiKeep * 0.65), ambMix);
      let keyCol = select(select(vec3f(1.06, 0.89, 0.68), vec3f(1.14, 0.68, 0.34), isFire), vec3f(1.04, 0.96, 0.84), isSpot);
      let relit = baseLit + (rgb + vec3f(0.04)) * keyCol * ((irradiance * select(0.95, 1.12, isSpot) + pl.rim * cone * 0.36 * flicker) * amt);
      let specCol = mix(keyCol, vec3f(1.0), 0.45) * (pl.spec * effFalloff * pl.shadow * flicker * amt);
      let volAir = sampleVolumetricScatter3D(eyePos, pos, lightPos, reach, ign) * cone * flicker * amt;
      let coreGlow = keyCol * ((invSmooth(0.0, select(0.14, 0.18, isFire), dist2D) * select(0.08, 0.05, isSpot) * (0.25 + 0.75 * pl.shadow) + volAir * select(0.22, 0.30, isSpot)) * flicker * amt);
      let outRgb = clamp(max(baseLit, softClipKnee(relit + specCol + coreGlow, 0.90)), vec3f(0.0), vec3f(1.0));
      return srgbToLinear(outRgb);
    }
  }
  let fallbackCol = select(vec3f(1.0, 0.90, 0.74), vec3f(0.74, 0.86, 1.0), ptrLightType == 2);
  let fallbackGlow = invSmooth(0.0, 0.42, dist2D) * 0.18 * probeAmt * ptrStrength;
  let outRgb = clamp(rgb + fallbackCol * fallbackGlow * (vec3f(1.0) - rgb), vec3f(0.0), vec3f(1.0));
  return srgbToLinear(outRgb);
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
  if (hasDepth && (atmo == 1u || atmo == 3u || atmo == 5u || atmo == 7u || atmo == 9u || atmo == 12u)) {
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
  if (allowCrisp) {
    let crispRgb = sampleCrispStill(tex, tuv, texSize, rgb);
    rgb = mix(crispRgb, rgb, smoothstep(0.0, 0.25, mapped.disocc));
  }

  var useBgForDof = false;
  if (mapped.disocc > 0.001) {
    let bgSample = textureSampleLevel(bgTex, texSampler, mapped.bgUv, 0.0);
    var bgRgb = bgSample.rgb;
    if (bgSample.a > 0.006) {
      useBgForDof = mapped.disocc > 0.5;
      if (dist.z > 0.0001) {
        bgRgb.r = textureSampleLevel(bgTex, texSampler, mirrorClampUv(mapped.bgUv + radial), 0.0).r;
        bgRgb.b = textureSampleLevel(bgTex, texSampler, mirrorClampUv(mapped.bgUv - radial), 0.0).b;
      }
    } else {
      bgRgb = sampleRgbWithCa(tex, mapped.bgUv, radial, dist.z);
    }
    let disoccW = smoothstep(0.15, 0.65, mapped.disocc);
    let disoccGrain = (hash21(uv * res) - 0.5) * 0.010 * disoccW;
    rgb = mix(rgb, max(vec3f(0.0), bgRgb + vec3f(disoccGrain)), disoccW);
  }

  var zCenter = dp.subjectZ;
  var skyCenter = 0.0;
  let depthDims = vec2i(textureDimensions(depthTex));
  if (hasDepth && inside > 0.0) {
    let invSpan = max(1e-4, dp.invMax - dp.invMin);
    let uSmooth = decodeNormInvDepthFast(depthTex, tuv, depthDims);
    zCenter = clamp(1.0 / max(dp.invMin + uSmooth * invSpan, 1e-4), 0.1, 150.0);
    skyCenter = decodeSkyFastDims(depthTex, tuv, depthDims);
    if (mapped.disocc > 0.001) {
      let zBg = clamp(1.0 / max(dp.invMin + mapped.dBg * invSpan, 1e-4), 0.1, 150.0);
      zCenter = mix(zCenter, zBg, smoothstep(0.15, 0.65, mapped.disocc));
    }
  }
  let opticalDof = hasDepth && (camBlur > 0.001 || rackActive > 0.5 || dp.focusZ > 0.0);

  if ((camBlur > 0.001 || opticalDof) && inside > 0.0) {
    // Convert output pixels to image UVs after object-fit: contain.
    let fit = min(res.x / texSize.x, res.y / texSize.y);
    let pxStep = 1.0 / max(vec2f(1.0), texSize * fit);
    let resScale = select(clamp(max(res.x, res.y) / 960.0, 0.65, 2.25), lensResolutionScale(res), opticalDof);
    let dofBaseUv = select(tuv, mapped.bgUv, useBgForDof);

    if (opticalDof) {
      let blurAmt = clamp(camBlur, 0.0, 1.0);
      let cocParams = computeOpticalCoc(zCenter, dp, blurAmt);
      let coc = cocParams.x;
      let invF = cocParams.y;
      let focalDeadzone = cocParams.z;
      let invSpread = cocParams.w;
      let invC = 1.0 / max(zCenter, 0.1);
      let cocScale = dp.depthStrength * smoothstep(0.045, 0.18, max(0.0, dp.invMax - dp.invMin));
      // 4-tap near-field CoC dilation lets defocused foreground bokeh feather gently across in-focus background edges.
      var nearMaxCoc = 0.0;
      if (!useBgForDof) {
        let probeR = pxStep * resScale * mix(3.2, 4.4, blurAmt);
        let p0 = decodeDepthZInvDims(depthTex, mirrorClampUv(dofBaseUv + vec2f( probeR.x,  probeR.y * 0.35)), depthDims, dp);
        let p1 = decodeDepthZInvDims(depthTex, mirrorClampUv(dofBaseUv + vec2f(-probeR.x, -probeR.y * 0.35)), depthDims, dp);
        let p2 = decodeDepthZInvDims(depthTex, mirrorClampUv(dofBaseUv + vec2f(-probeR.x * 0.35,  probeR.y)), depthDims, dp);
        let p3 = decodeDepthZInvDims(depthTex, mirrorClampUv(dofBaseUv + vec2f( probeR.x * 0.35, -probeR.y)), depthDims, dp);
        let c0 = opticalCocCurve(abs(p0.y - invF), focalDeadzone, invSpread) * cocScale * invSmooth(zCenter * 0.80, zCenter * 0.94, p0.x);
        let c1 = opticalCocCurve(abs(p1.y - invF), focalDeadzone, invSpread) * cocScale * invSmooth(zCenter * 0.80, zCenter * 0.94, p1.x);
        let c2 = opticalCocCurve(abs(p2.y - invF), focalDeadzone, invSpread) * cocScale * invSmooth(zCenter * 0.80, zCenter * 0.94, p2.x);
        let c3 = opticalCocCurve(abs(p3.y - invF), focalDeadzone, invSpread) * cocScale * invSmooth(zCenter * 0.80, zCenter * 0.94, p3.x);
        nearMaxCoc = max(max(c0, c1), max(c2, c3));
      }
      let gatherCoc = max(coc, nearMaxCoc * 0.65);
      if (gatherCoc * resScale > 0.055) {
        let dofRadius = pxStep * resScale * gatherCoc * 6.0;
        let ang = interleavedGradientNoise(uv * res) * 6.2831853;
        let cs = cos(ang);
        let sn = sin(ang);
        // Smooth C1 center-tap weight and depth-bleed curves preserve intermediate depth gradation across focus sweeps.
        let centerWeight = mix(0.92, 0.18, smoothstep(0.04, 0.85, coc));
        let bgCleanGate = smoothstep(0.14, 0.42, coc);
        let farCocOpen = smoothstep(0.10, 0.48, coc);
        let centerAcc = srgbToLinear(rgb);
        var dofSum = centerAcc * centerWeight;
        var dofWeight = max(0.0001, centerWeight);
        for (var i: i32 = 0; i < 16; i++) {
          let tap = VOGEL16[i];
          let rotTap = vec2f(tap.x * cs - tap.y * sn, tap.x * sn + tap.y * cs);
          let sUv = mirrorClampUv(dofBaseUv + rotTap * dofRadius);
          var tapRgb: vec3f;
          var tapZ: f32;
          var tapInvZ: f32;
          var sharpFgOcc = 0.0;
          var tapCoc = coc;
          if (useBgForDof) {
            let bgTap = textureSampleLevel(bgTex, texSampler, sUv, 0.0);
            tapRgb = select(textureSampleLevel(tex, texSampler, sUv, 0.0).rgb, bgTap.rgb, bgTap.a > 0.006);
            tapZ = zCenter;
            tapInvZ = invC;
          } else {
            let zInv = decodeDepthZInvDims(depthTex, sUv, depthDims, dp);
            tapZ = zInv.x;
            tapInvZ = zInv.y;
            tapCoc = opticalCocCurve(abs(tapInvZ - invF), focalDeadzone, invSpread) * cocScale;
            let closerPre = invSmooth(zCenter * 0.80, zCenter * 0.94, tapZ);
            // Sample inpainted bgTex ONLY when a defocused background tap is occluded by a closer IN-FOCUS foreground object!
            let rawTapRgb = textureSampleLevel(tex, texSampler, sUv, 0.0).rgb;
            let wantCleanBg = bgCleanGate * closerPre * (1.0 - smoothstep(0.04, 0.28, tapCoc));
            if (wantCleanBg > 0.001) {
              let bgTap = textureSampleLevel(bgTex, texSampler, sUv, 0.0);
              sharpFgOcc = select(0.0, wantCleanBg, bgTap.a > 0.006);
              tapRgb = mix(rawTapRgb, bgTap.rgb, sharpFgOcc);
            } else {
              tapRgb = rawTapRgb;
            }
          }
          let tapLuma = dot(tapRgb, vec3f(0.299, 0.587, 0.114));
          let bokehBoost = 1.0 + smoothstep(0.80, 0.99, tapLuma) * gatherCoc * 0.28;
          // Continuous depth-respecting bleed rejection + translucent foreground bokeh spill:
          let closerAmt = invSmooth(zCenter * 0.82, zCenter * 0.96, tapZ);
          let fartherAmt = smoothstep(zCenter * 1.04, zCenter * 1.20, tapZ);
          let baseDepthW = 0.015 + 0.985 * max(coc, tapCoc);
          let closerW = mix(max(0.02, tapCoc * smoothstep(0.04, 0.22, tapCoc)), baseDepthW, sharpFgOcc);
          let fartherW = mix(0.03, baseDepthW, farCocOpen);
          let depthW = mix(mix(baseDepthW, closerW, closerAmt), fartherW, fartherAmt * (1.0 - closerAmt));
          let w = depthW * bokehBoost;
          dofSum += srgbToLinear(tapRgb) * w;
          dofWeight += w;
        }
        // The aperture controls blur radius. Retaining a sharp copy at
        // large radii creates double edges and crunchy background texture.
        let dofMix = max(smoothstep(0.055, 0.32, coc * resScale),
                         0.48 * smoothstep(0.15, 0.75, nearMaxCoc));
        rgb = linearToSrgb(mix(centerAcc, dofSum / dofWeight, dofMix));
      }
    }

    if (!opticalDof) {
      // No depth map: use a centered, softly weighted aperture with a
      // continuous radius. Paired samples keep the centroid fixed.
      let radius = pxStep * resScale * (6.0 * clamp(camBlur, 0.0, 1.0));
      let angle = interleavedGradientNoise(uv * res) * 3.14159265;
      let axis = vec2f(cos(angle), sin(angle));
      let rotation = mat2x2f(axis, vec2f(-axis.y, axis.x));
      var bSum = srgbToLinear(rgb);
      var total = 1.0;
      for (var i: i32 = 0; i < 16; i++) {
        let tap = VOGEL16[i];
        let offset = (rotation * tap) * radius;
        let w = 1.0 - 0.84 * dot(tap, tap);
        let a = textureSampleLevel(tex, texSampler, mirrorClampUv(tuv + offset), 0.0).rgb;
        let b = textureSampleLevel(tex, texSampler, mirrorClampUv(tuv - offset), 0.0).rgb;
        bSum += (srgbToLinear(a) + srgbToLinear(b)) * w;
        total += 2.0 * w;
      }
      rgb = linearToSrgb(bSum / total);
    }
  }

  if (inside > 0.0 && applyGrading) {
    rgb = applyColorGrade(rgb, uv, res, t, atmo, light, 1.0, zCenter, dp, hasDepth, false);
  }

  let undistorted = abs(dist.x) + abs(dist.y) < 1e-6;
  let isRevealed = mapped.disocc > 0.25;
  let effUv = select(tuv, mapped.bgUv, isRevealed);
  let px = ParallaxSample(effUv, mapped.inside, zCenter, skyCenter, undistorted, isRevealed);
  return SceneResult(vec4f(clamp(rgb, vec3f(0.0), vec3f(1.0)) * inside, inside), px);
}
`;

const WGSL_LAYER_RENDERER = /* wgsl */ `
// Only the slowly varying, warped density fields run at half width and
// height. Scattering, visibility, masks, refraction and lights stay full size.
fn volumeNoise(atmo: u32, midAuv: vec2f, farAuv: vec2f, t: f32) -> vec2f {
  if (atmo == 3u) {
    let curl = atmosphereFlow(midAuv * 1.6 + vec2f(t * 0.035, 1.7 - t * 0.028)) * 0.12;
    let n1 = fbm((midAuv + curl) * 2.1 + vec2f(t * 0.068, sin(t * 0.12) * 0.045));
    let n2 = fbm3((farAuv - curl * 0.45) * 3.3 + vec2f(-t * 0.044, 2.4 + cos(t * 0.09) * 0.04)) * 1.0714;
    return vec2f(n1, n2);
  }
  let warp1 = atmosphereFlow(midAuv * 2.1 + vec2f(4.1, t * 0.14)) * 0.19;
  let warp2 = atmosphereFlow(farAuv * 3.0 + vec2f(2.7, t * 0.10)) * 0.125;
  let s1 = fbm((midAuv + warp1) * 2.5 + vec2f(sin(t * 0.24) * 0.16, t * 0.19));
  let s2 = fbm3((farAuv + warp2) * 4.2 + vec2f(-t * 0.08, t * 0.27)) * 1.0714;
  return vec2f(s1, s2);
}

@fragment
fn fsVolume(in: VSOut) -> @location(0) vec4f {
  let res = u.timeParams.xy;
  let dp = frontDepthParams();
  let aspect = res.x / res.y;
  let px = unpackParallaxAt(frontBgTex, in.uv * res, in.uv, dp);
  let useD = dp.hasDepth > 0.5 && dp.depthStrength > 0.01 && px.inside > 0.5;
  let strata = computeDepthStrata(dp, u.layerParams.y, u.layerParams.z, px.zScene, useD);
  let orbit = u.camera3dParams.xy;
  let phase = u.airControl.y;
  let jitter = fract(vec2f(0.754878, 0.569840) * phase + 0.5) - 0.5;
  let world = cameraUv(in.uv + jitter / res, u.cam, u.camExtra.x, aspect, dp, orbit);
  let mid = planeParallaxUv(world, u.cam, strata.z2, dp, orbit) * vec2f(aspect, 1.0);
  let far = planeParallaxUv(world, u.cam, strata.z3, dp, orbit) * vec2f(aspect, 1.0);
  let field = volumeNoise(u.effectIds.x, mid, far, max(0.0, u.timeParams.z));
  return vec4f(field, select(0.0, px.zScene, useD), px.inside);
}

// Binding 5 is free during a layer pass. Reject neighbors across silhouettes
// and evaluate locally if a thin feature falls between all four samples.
fn volumeField(
  atmo: u32, worldUv: vec2f, aspect: f32, uv: vec2f, t: f32, z: f32,
  zMid: f32, zFar: f32, dp: DepthParams, cam: vec4f, orbit: vec2f, useD: bool
) -> vec2f {
  if (u.transitionParams.w > 0.5) {
    if (!useD) { return textureSampleLevel(frontDepthTex, texSampler, uv, 0.0).xy; }
    let dims = vec2i(textureDimensions(frontDepthTex));
    let point = uv * vec2f(dims) - 0.5;
    let base = vec2i(floor(point));
    let f = fract(point);
    var total = 0.0;
    var sum = vec2f(0.0);
    for (var i = 0; i < 4; i++) {
      let offset = vec2i(i % 2, i / 2);
      let tap = textureLoad(frontDepthTex, clamp(base + offset, vec2i(0), dims - 1), 0);
      let spatial = mix(1.0 - f, f, vec2f(offset));
      // Reject taps across a depth break before normalizing the remaining weights.
      let relativeGap = abs(tap.z - z) / max(0.1, min(tap.z, z));
      let w = spatial.x * spatial.y * tap.w * invSmooth(0.015, 0.075, relativeGap);
      total += w;
      sum += tap.xy * w;
    }
    if (total > 0.12) { return sum / total; }
  }
  let mid = planeParallaxUv(worldUv, cam, zMid, dp, orbit) * vec2f(aspect, 1.0);
  let far = planeParallaxUv(worldUv, cam, zFar, dp, orbit) * vec2f(aspect, 1.0);
  return volumeNoise(atmo, mid, far, t);
}

// Light intercepted by airborne material. Use the same tracked anchors,
// motion curves and cue clock as the direct light on scene surfaces.
fn airRadiance(uv: vec2f, world: vec2f, aspect: f32, z: f32, dp: DepthParams, useD: bool) -> vec3f {
  let t = u.timeParams.z;
  let seed = u.mixParams.y;
  let metric = vec2f(aspect, 1.0);
  var energy = vec3f(0.0);
  for (var i = 0; i < 2; i++) {
    let source = u.airLights[i * 2];
    let kind = i32(source.w);
    if (kind == 0) { break; }
    let color = u.airLights[i * 2 + 1];
    let style = i32(color.w);
    let dyn = evalLightDynamics(t, u.lightStyleParams.z, seed, u.lightningParams.x, style % 16);
    var power = dyn.z;
    var origin = dp.warmAnchor.xy;
    var reach = 0.54;
    if (kind == 1) {
      let bolt = lightningEnvelope(t, seed, u.lightningParams.x);
      power = bolt.x * 4.0;
      origin = vec2f(bolt.y, 0.16);
      reach = 1.55;
    } else if (kind == 2) {
      power = pow(max(0.0, 1.0 - u.cueParams.x / 0.45), 1.35);
      origin = vec2f(0.5);
      reach = 1.45;
    } else if (kind == 3 || kind == 5) {
      let flicker = kind == 5;
      origin = select(vec2f(0.5 + sin(t * 0.22) * 0.05, 0.42 + cos(t * 0.18) * 0.035),
        vec2f(0.5 + sin(t * 5.3) * 0.018, 0.62 + cos(t * 7.1) * 0.01), flicker);
      if (useD) { origin = mix(origin, dp.warmAnchor.xy, dp.warmAnchor.w * dp.depthStrength); }
      if (flicker) { power *= 0.72 + 0.22 * sin(t * 6.7) + 0.12 * sin(t * 11.3 + 1.4); }
    } else if (kind == 12) {
      origin = dp.skyDir;
      reach = 1.55;
      power *= 0.58;
    } else {
      origin = select(vec2f(0.5, 0.44), dp.subjectUv, useD);
      if (kind == 11 && useD) {
        origin = mix(dp.subjectUv, dp.warmAnchor.xy, clamp(dp.warmAnchor.w, 0.15, 1.0));
      }
    }
    origin = select(origin, source.xy, source.x >= 0.0) + dyn.xy;
    let delta = (world - origin) * metric;
    var falloff = invSmooth(0.0, reach, length(delta));
    if (kind == 10 || style / 16 == 2) {
      let axis = vec2f(origin.x, -0.12);
      let along = clamp((world.y - axis.y) / max(0.15, origin.y - axis.y), 0.0, 1.0);
      let cone = invSmooth(0.01, 0.045 + 0.26 * along, abs(delta.x)) * invSmooth(0.0, 0.32, delta.y);
      falloff = max(falloff * 0.55, cone);
    }
    if (useD && source.z > 0.05) {
      falloff *= smoothstep(0.44, 1.02, z / source.z);
    }
    energy += color.rgb * (falloff * power);
  }
  if (u.airControl.z > 0.0) {
    let d = (uv - u.pointerParams.xy) * metric;
    var pool = invSmooth(0.0, 0.46, length(d));
    if (u.airControl.w > 0.5) {
      let cone = invSmooth(0.0, 0.035 + 0.21 * uv.y, abs(d.x)) * invSmooth(0.0, 0.16, d.y);
      pool = max(pool, cone);
    }
    energy += vec3f(1.0, 0.90, 0.72) * (pool * u.airControl.z);
  }
  return min(energy, vec3f(1.8));
}

fn volumeOver(
  atmo: u32, screenUv: vec2f, worldUv: vec2f, aspect: f32, t: f32,
  dp: DepthParams, zScene: f32, useD: bool, skyEff: f32, strata: DepthStrata,
  cam: vec4f, orbit: vec2f, layerAnchor: vec4f
) -> vec4f {
  let zMid = strata.z2;
  let zFar = strata.z3;
  let zTest = strata.zTest;
  let ds = dp.depthStrength;
  let field = volumeField(atmo, worldUv, aspect, screenUv, t, zScene, zMid, zFar, dp, cam, orbit, useD);
  var over = vec4f(0.0);
  if (atmo == 3u) {
    let n1 = field.x;
    let n2 = field.y;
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
  } else {
    let s1 = field.x;
    let s2 = field.y;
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
  }
  if (over.a > 0.001) {
    let incident = airRadiance(screenUv, worldUv, aspect, zScene, dp, useD);
    let scatter = 1.0 - exp(-2.2 * over.a);
    let tint = mix(over.rgb, over.rgb * incident, clamp(max(incident.r, max(incident.g, incident.b)) * 0.52, 0.0, 0.75));
    over = vec4f(tint + incident * (scatter * 0.20), over.a);
  }
  return over;
}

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
  camOrbit: vec2f,
  camBlur: f32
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
  var dRevealed = false;
  if (needDepth) {
    if (cachedPx.valid) {
      dTuv = cachedPx.tuv;
      dInside = cachedPx.inside;
      dRevealed = cachedPx.revealed;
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
      dRevealed = px.revealed;
      if (ds > 0.01) {
        zScene = px.zScene;
        skyScene = px.skyScene;
      }
    }
  }
  let useD = ds > 0.01 && dInside > 0.5;
  var surf = SurfaceInfo(zScene, zScene, skyScene, 0.0, 0.0, 0.0, 0.0, 0.0);
  if (needDepth) {
    surf = resolveSurfaceInfo(depthTex, dTuv, zScene, skyScene, dp, useD, maskMode, hasMask,
      hasSceneSeg && dInside > 0.5 && !dRevealed, atmo == 1u || atmo == 2u, windSlope(t, shotSeed));
  }
  let zOcc = surf.zOcc;
  let skyEff = surf.sky;
  let ign = fract(interleavedGradientNoise(screenUv * res) + u.airControl.y * 0.618034);

  // Lazy precomputed normal+AO cache: on newly revealed background pixels, keep clean camera-facing normal
  // so 3D lights NEVER emboss foreground character face/shoulder normals onto the revealed background!
  var normalCached = vec3f(0.0, 0.0, -1.0);
  var aoCached = 1.0;
  var hasNormal = dRevealed;
  var wetGloss = 0.0;
  let eyePos3D = cameraEyePos3D(texSize, dp, cam, camOrbit);

  // --- Atmosphere Pass ---
  if (atmo > 0u) {
    let strata = computeDepthStrata(dp, maskMode, maskRefZ, zOcc, useD);
    let zNear = strata.z0;
    let zMid1 = strata.z1;
    let zMid = strata.z2;
    let zFar = strata.z3;
    let ps = strata.persp;
    let zTest = strata.zTest;

    if (atmo == 1u) { // True 3D spatial rain: sparse foreground air -> dense depth/SAM-occluded midground & far curtains + 3D world-space floor puddles + character top-contour spray + wet vertical walls
    let uvNear = planeParallaxUv(worldUv, cam, zNear, dp, camOrbit);
    let uvMid1 = planeParallaxUv(worldUv, cam, zMid1, dp, camOrbit);
    let uvMid = planeParallaxUv(worldUv, cam, zMid, dp, camOrbit);
    let uvFar = planeParallaxUv(worldUv, cam, zFar, dp, camOrbit);
    let bokehNear = planeBokehScale(zNear, dp, camBlur);
    let bokehMid1 = planeBokehScale(zMid1, dp, camBlur);
    let bokehMid = planeBokehScale(zMid, dp, camBlur);
    let bokehFar = planeBokehScale(zFar, dp, camBlur);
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
      let exposed = 1.0 - surf.sheltered * (0.18 + 0.26 * f32(k));
      rainSum += rainLayerDepth(rUvs[k], res, t, sc, rp.x, rp.y, rp.z, rBokeh[k], rZMin[k], rZMax[k], zTest, dp, useD) * rp.w * exposed;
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
        let nAo = sampleSceneNormalAo(normalAoTex, dTuv, dRevealed);
        normalCached = nAo.xyz;
        aoCached = nAo.w;
        hasNormal = true;
        let notSky = 1.0 - smoothstep(0.22, 0.72, skyEff);
        let upFacing = smoothstep(0.40, 0.78, -normalCached.y) * notSky * openSuppress;
        let notChar = 1.0 - smoothstep(0.15, 0.55, surf.charCov);
        let floorMask = upFacing * notChar * shelterFactor;
        let vertMask = (1.0 - smoothstep(0.18, 0.52, abs(normalCached.y))) * notSky * openSuppress * notChar * shelterFactor;
        let eyeDirRain = normalize(eyePos3D - pos3D);
        let fresnel = pow(clamp(1.0 - max(0.0, dot(normalCached, eyeDirRain)), 0.0, 1.0), 2.1);

        // 1) Horizontal floors / ground / tables: true 3D world-space (pos.x, pos.z) perspective puddle ripples & wet sheen.
        let splashAngleFade = smoothstep(0.50, 0.80, -normalCached.y);
        let vistaFade = 1.0 - smoothstep(7.0, 14.0, dp.zP25);
        if (floorMask > 0.01 && vistaFade > 0.01 && distFade > 0.02) {
          floorSplash = rainFloorSplash3D(pos3D.xz, t, zOcc, dp) * floorMask * splashAngleFade * vistaFade * distFade * ds;
          // Analytic buildup is stable across seeks and independent of FPS.
          let pooling = (1.0 - exp(-t * 0.32)) * noise2(pos3D.xz * 1.35 + shotSeed);
          wetFloorSheen = floorMask * (0.04 + 0.10 * fresnel + 0.08 * warmRainCatch + 0.14 * pooling) * distFade * ds * vistaFade;
          // Dampen exposed wet ground slightly to add realistic wet-surface contrast under specular ripples.
          ambient *= mix(vec3f(1.0), vec3f(0.88, 0.91, 0.96), floorMask * distFade * ds * (0.12 + pooling * 0.70));
        }
        // 2) Characters & foreground solid objects: wet-shoulder rim glint + crown/shoulder impact spray (NO flat floor puddles!).
        let charTop = upFacing * surf.charCov * shelterFactor;
        if (charTop > 0.0) {
          charTopSplash = rainEdgeSplash(dTuv, aspect, t * 1.1) * charTop * distFade * ds;
        }
        charRimGlint = fresnel * (0.25 + 0.75 * clamp(-normalCached.y + 0.45, 0.0, 1.0)) * max(surf.solidCov, upFacing * 0.65) * notSky * openSuppress * 0.13 * distFade * ds;
        // 3) Vertical & sloped architectural walls: tangent-plane gravity-aligned damp runnels with droplet beads.
        let wallDistFade = invSmooth(clamp(dp.subjectZ * 1.15, 4.5, 9.0), clamp(dp.subjectZ * 1.85, 7.5, 11.0), zOcc) * vistaFade;
        if (vertMask > 0.02 && wallDistFade > 0.01) {
          wallRunnel = rainWallRunnels3D(pos3D, normalCached, t, dp) * vertMask * wallDistFade * distFade * ds * 0.11;
        }
        // Wet surface gloss feeds into lighting passes for crisp specular reflections on wet floors, shoulders, and walls.
        wetGloss = clamp((floorMask * 0.92 + charTop * 0.78 + vertMask * 0.36 + surf.topEdge * 0.50) * distFade * ds, 0.0, 1.0);
      }
      // 4) Top silhouette contours (heads, shoulders, umbrellas, roof eaves, awnings): bouncing impact spray.
      var contourSplash = 0.0;
      if (surf.topEdge > 0.0) {
        contourSplash = rainEdgeSplash(dTuv, aspect, t) * surf.topEdge * distFade * openSuppress * select(0.75, ds, useD);
      }
      let impactCol = mix(vec3f(0.84, 0.92, 1.0), rainCol, 0.48);
      let impactAmt = clamp(floorSplash * 0.36 + wetFloorSheen + contourSplash * 0.40 + charTopSplash * 0.36 + charRimGlint + wallRunnel, 0.0, 0.48);
      scr = addScreen(scr, impactCol, impactAmt);
    }

    let mistNoise = 0.84 + 0.32 * noise2(vec2f(uvFar.x * aspect * 3.0 + t * 0.24, uvFar.y * 4.0));
    let groundFog = select(1.0, 0.18 + 0.82 * (1.0 - exp(-1.95 * max(0.0, zTest - strata.zFloor) / max(2.5, zFar - strata.zFloor))), useD);
    let mist = (smoothstep(0.62, 1.0, screenUv.y) * 0.055 + select(0.0, groundFog * 0.065 * (1.0 - skyEff * 0.68), useD)) * mistNoise * groundFog;
    over = blendOver(over, vec3f(0.71, 0.81, 0.91), clamp(mist, 0.0, 0.14));
  } else if (atmo == 2u) { // 4-strata per-flake depth & SAM-occluded swirling snow + optical DoF bokeh + winter distance haze
    let uvNear = planeParallaxUv(worldUv, cam, zNear, dp, camOrbit);
    let uvMid1 = planeParallaxUv(worldUv, cam, zMid1, dp, camOrbit);
    let uvMid = planeParallaxUv(worldUv, cam, zMid, dp, camOrbit);
    let uvFar = planeParallaxUv(worldUv, cam, zFar, dp, camOrbit);
    let bokehNear = planeBokehScale(zNear, dp, camBlur);
    let bokehMid1 = planeBokehScale(zMid1, dp, camBlur);
    let bokehMid = planeBokehScale(zMid, dp, camBlur);
    let bokehFar = planeBokehScale(zFar, dp, camBlur);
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
      vec4f(0.15, 2.55 + 0.55 * (bokehNear - 1.0), 0.56, 0.36),
      vec4f(0.12, 2.25, 0.42, 0.60),
      vec4f(0.12, 2.10, 0.38, 0.52),
      vec4f(0.095, 1.95, 0.36, 0.36)
    );
    var sBokeh = array<f32, 4>(bokehNear, bokehMid1, bokehMid, bokehFar);
    var sZMin = array<f32, 4>(zNear * 0.78, zNear * 1.05, zMid1, zMid);
    var sZMax = array<f32, 4>(zNear * 1.18, zMid1, zMid, zFar * 1.15);
    var snowSum = 0.0;
    let gust = windSlope(t, shotSeed);
    for (var k: i32 = 0; k < 4; k++) {
      let gs = sGridSpd[k];
      let sh = sShape[k];
      let bk = sBokeh[k];
      let drift = vec2f((gust - 0.24) * (0.28 + uvNear.y * 0.45) / aspect, 0.0);
      let dotS = particleDotsDepth(sUvs[k] + drift, aspect, t, gs.x * ps, -gs.y * spdScale, gs.z * spdScale, gs.w, sh.x * bk, sh.y, sh.z, 0.14, bk, sZMin[k], sZMax[k], zTest, dp, useD);
      snowSum += dotS.x * sh.w * (1.0 - surf.sheltered * (0.18 + 0.26 * f32(k)));
    }
    let snowA = clamp(snowSum, 0.0, 0.92);
    var snowCol = vec3f(0.94, 0.97, 1.0);
    if (useD) {
      let warmFlake = invSmooth(0.0, 0.55, length((worldUv - dp.warmAnchor.xy) * vec2f(aspect, 1.0))) * dp.warmAnchor.w;
      snowCol = mix(snowCol, vec3f(1.0, 0.95, 0.88), clamp(warmFlake * 0.45, 0.0, 0.40));
      let frostHaze = (1.0 - exp(-1.15 * max(0.0, zTest - zMid1) / max(3.0, zFar - zMid1))) * (1.0 - skyEff * 0.72) * 0.11 * ds;
      over = blendOver(over, vec3f(0.84, 0.90, 0.97), clamp(frostHaze, 0.0, 0.16));
      if (maskMode != 1.0 && skyEff < 0.8 && surf.charCov < 0.5) {
        let normalAo = sampleSceneNormalAo(normalAoTex, dTuv, dRevealed);
        normalCached = normalAo.xyz;
        aoCached = normalAo.w;
        hasNormal = true;
        let shelf = smoothstep(0.46, 0.86, -normalCached.y);
        // Distant normals become unreliable where the ground meets the horizon.
        let rangeFade = invSmooth(max(4.0, dp.zP50), max(8.0, dp.zP50 * 1.8), zOcc);
        let exposed = (1.0 - surf.sheltered) * (1.0 - surf.openCov) *
          invSmooth(0.2, 0.8, skyEff) * invSmooth(0.1, 0.5, surf.charCov) * rangeFade;
        let settled = (1.0 - exp(-0.19 * t)) * max(shelf, surf.topEdge * 0.48);
        let cover = settled * exposed * (0.55 + 0.45 * noise2(dTuv * vec2f(62.0, 42.0) + shotSeed));
        over = blendOver(over, snowCol, cover * ds * 0.36);
      }
    }
    over = blendOver(over, snowCol, snowA);
  } else if (atmo == 3u || atmo == 7u) {
    over = volumeOver(atmo, screenUv, worldUv, aspect, t, dp, zScene, useD, skyEff, strata, cam, camOrbit, layerAnchor);
  } else if (atmo == 4u) { // 3-strata per-mote depth & SAM-occluded floating dust with specular twinkle & key-light illumination
    let uvNear = planeParallaxUv(worldUv, cam, zNear, dp, camOrbit);
    let uvMid1 = planeParallaxUv(worldUv, cam, zMid1, dp, camOrbit);
    let uvFar = planeParallaxUv(worldUv, cam, zFar, dp, camOrbit);
    let bokehNear = planeBokehScale(zNear, dp, camBlur);
    let bokehMid1 = planeBokehScale(zMid1, dp, camBlur);
    let bokehFar = planeBokehScale(zFar, dp, camBlur);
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
    let uvNear = planeParallaxUv(worldUv, cam, zNear, dp, camOrbit);
    let uvMid1 = planeParallaxUv(worldUv, cam, zMid1, dp, camOrbit);
    let uvMid = planeParallaxUv(worldUv, cam, zMid, dp, camOrbit);
    let bokehNear = planeBokehScale(zNear, dp, camBlur);
    let bokehMid1 = planeBokehScale(zMid1, dp, camBlur);
    let bokehMid = planeBokehScale(zMid, dp, camBlur);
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
  } else if (atmo == 6u) { // Adaptive IGN-jittered depth + SAM-occluded volumetric sunbeams + sunlit dust motes
    let autoOrigin = select(vec2f(0.24, 0.05), dp.skyDir, useD);
    let skyOrigin = select(autoOrigin, layerAnchor.xy, layerAnchor.z > 0.5);
    let sunPos = vec2f(skyOrigin.x * aspect, skyOrigin.y - select(0.10, 0.04, layerAnchor.z > 0.5));
    let delta = wAuv - sunPos;
    let dist = length(delta);
    // Place the angular wrap above the source, outside the downward cone.
    // Fade unresolved spokes into the glow within a few pixels of the origin.
    let radiusPx = dist * res.y;
    let cone = smoothstep(-0.25, 0.48, delta.y / max(dist, 0.00001))
      * invSmooth(0.04, 1.88, dist / max(1.0, aspect * 0.85)) * smoothstep(2.0, 14.0, radiusPx);
    var baseShafts = 0.0;
    if (cone > 0.0) {
      let angle = 1.57079633 - atan2(delta.x, delta.y);
      let r1 = fbm3(vec2f(angle * 7.5 + sin(t * 0.16) * 0.22, dist * 1.15 - t * 0.04));
      let r2 = fbm2(vec2f(angle * 14.5 - t * 0.06, dist * 1.9 - t * 0.05));
      let phase = 0.50 + 0.50 * pow(invSmooth(0.0, 1.25, dist / max(0.8, aspect * 0.85)), 1.35);
      baseShafts = (smoothstep(0.32, 0.78, r1) * 0.72 + smoothstep(0.34, 0.72, r2) * 0.36) * cone * phase;
    }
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
      // Short rays cross fewer unique depth texels. Keep one stratified
      // sample per interval, with the same jitter every frame.
      let rayPixels = length((startTexUv - dTuv) * vec2f(dDims));
      let steps = i32(clamp(ceil(rayPixels / 8.0), 6.0, 16.0));
      let invSteps = 1.0 / f32(steps);
      for (var s: i32 = 0; s < steps; s++) {
        let frac = (f32(s) + 0.075 + ign * 0.85) * invSteps;
        let rayUv = mix(dTuv, startTexUv, frac);
        let rayTap = decodeDepthFastDims(depthTex, rayUv, dDims, dp);
        var passOpen = max(rayTap.y, smoothstep(skyThresh * 0.62, skyThresh * 1.12, rayTap.x));
        if (samCastShadow) {
          let mOcc = textureSampleLevel(maskTex, texSampler, rayUv, 0.0).r;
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
      rayTrans = occAccum * invSteps;
      let depthMix = smoothstep(strata.zFloor * 0.88, max(zFarMid, strata.zFloor + 1.5), zTest) * (0.28 + 0.72 * rayTrans);
      shafts = baseShafts * mix(1.0, depthMix, ds * 0.90);
    }
    var sunlitMotes = 0.0;
    let moteGate = clamp(shafts * 2.4 * rayTrans, 0.0, 1.0);
    if (moteGate > 0.004) {
      let uvMid1 = planeParallaxUv(worldUv, cam, zMid1, dp, camOrbit);
      let bokehMid1 = planeBokehScale(zMid1, dp, camBlur);
      let moteSample = particleDotsDepth(uvMid1, aspect, t * 0.85, 12.5 * ps, 0.02, -0.06, 0.58, 0.078 * bokehMid1, 2.2, 0.44, 0.38, bokehMid1, zNear, zFar, zTest, dp, useD);
      sunlitMotes = moteSample.x * moteGate * 0.34;
    }
    let sourceGlow = invSmooth(0.0, 0.92 * aspect, dist) * 0.14;
    let beamCol = mix(vec3f(1.0, 0.90, 0.68), vec3f(1.0, 0.96, 0.86), clamp(invSmooth(0.0, 0.65 * aspect, dist), 0.0, 1.0));
    scr = addScreen(scr, beamCol, clamp(shafts * 0.42 + sourceGlow + sunlitMotes, 0.0, 0.64));
  } else if (atmo == 8u) { // 3-strata per-petal depth & SAM-occluded tumbling notched blossoms with 3D flip shading & DoF bokeh
    let uvNear = planeParallaxUv(worldUv, cam, zNear, dp, camOrbit);
    let uvMid1 = planeParallaxUv(worldUv, cam, zMid1, dp, camOrbit);
    let uvFar = planeParallaxUv(worldUv, cam, zFar, dp, camOrbit);
    let bokehNear = planeBokehScale(zNear, dp, camBlur);
    let bokehMid1 = planeBokehScale(zMid1, dp, camBlur);
    let bokehFar = planeBokehScale(zFar, dp, camBlur);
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
      let nAo = sampleSceneNormalAo(normalAoTex, dTuv, dRevealed);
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
    let uvNear = planeParallaxUv(worldUv, cam, zNear, dp, camOrbit);
    let uvMid1 = planeParallaxUv(worldUv, cam, zMid1, dp, camOrbit);
    let uvMid = planeParallaxUv(worldUv, cam, zMid, dp, camOrbit);
    let bokehNear = planeBokehScale(zNear, dp, camBlur);
    let bokehMid1 = planeBokehScale(zMid1, dp, camBlur);
    let bokehMid = planeBokehScale(zMid, dp, camBlur);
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
    let uvNear = planeParallaxUv(worldUv, cam, zNear, dp, camOrbit);
    let uvMid1 = planeParallaxUv(worldUv, cam, zMid1, dp, camOrbit);
    let uvFar = planeParallaxUv(worldUv, cam, zFar, dp, camOrbit);
    let bokehNear = planeBokehScale(zNear, dp, camBlur);
    let bokehMid1 = planeBokehScale(zMid1, dp, camBlur);
    let bokehFar = planeBokehScale(zFar, dp, camBlur);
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
  } else if (atmo == 11u) { // Planar water reflection surface ripples, Fresnel tint & wave-crest specular glints
    let isInsideMask = maskMode > 0.5 && maskMode < 1.5;
    let waterLineY = select(0.62, clamp(layerAnchor.y, 0.05, 0.92), layerAnchor.z > 0.5);
    let rawDy = select(worldUv.y - waterLineY, max(0.004, screenUv.y - waterLineY), isInsideMask);
    if (rawDy > 0.0 || isInsideMask) {
      let dy = max(0.006, rawDy);
      let perspV = 1.0 / (dy + 0.055);
      let waveA = sin(perspV * 14.5 - t * 2.35 + fbm2(vec2f(wAuv.x * 5.2 + t * 0.24, perspV * 0.55)) * 4.2);
      let waveB = sin(perspV * 27.0 + t * 1.85 + wAuv.x * 11.0);
      let waves = waterWaveGain(perspV, res.y);
      let crest = smoothstep(0.52, 0.96, waveA * waves.x * 0.65 + waveB * waves.y * 0.35);
      var planeGate = select(smoothstep(-0.01, 0.045, rawDy), 1.0, isInsideMask);
      if (useD && !isInsideMask) {
        let nAo = sampleSceneNormalAo(normalAoTex, dTuv, dRevealed);
        normalCached = nAo.xyz;
        aoCached = nAo.w;
        hasNormal = true;
        let horizSurface = smoothstep(0.24, 0.68, -normalCached.y) * (1.0 - smoothstep(0.25, 0.75, skyEff));
        planeGate *= mix(1.0, max(horizSurface, 0.18), ds * 0.85) * (1.0 - surf.charCov * 0.92);
      }
      let fresnel = clamp(0.24 + 0.62 * pow(clamp(dy / max(0.14, 1.0 - waterLineY), 0.0, 1.0), 0.78), 0.0, 0.92);
      over = blendOver(over, vec3f(0.10, 0.18, 0.28), planeGate * fresnel * 0.22);
      let glintCol = mix(vec3f(0.72, 0.88, 1.0), vec3f(1.0, 0.92, 0.78), select(0.0, dp.warmAnchor.w * 0.55, useD));
      scr = addScreen(scr, glintCol, clamp(crest * planeGate * (0.14 + 0.18 * fresnel), 0.0, 0.36));
    }
  } else if (atmo == 12u) { // Standalone convective heat haze shimmer & sun-baked horizon mirage veil
    let mirageBand = smoothstep(0.18, 0.96, worldUv.y);
    let depthAir = select(mirageBand, mix(0.18, 1.0, smoothstep(dp.zP10, max(dp.zP10 + 2.5, dp.zP90 * 0.88), zTest)), useD);
    let boil = fbm2(vec2f(wAuv.x * 5.8 + sin(t * 0.9) * 0.16, wAuv.y * 4.4 + t * 1.35));
    let shimmerVeil = smoothstep(0.38, 0.84, boil) * depthAir * 0.095;
    over = blendOver(over, vec3f(0.98, 0.91, 0.78), shimmerVeil);
    scr = addScreen(scr, vec3f(1.0, 0.88, 0.68), shimmerVeil * 0.55);
  }
  }

  // Illuminate the particle coverage before direct surface lighting so
  // dark empty space stays dark and the same mask controls both terms.
  if (atmo == 1u || atmo == 2u || atmo == 4u || atmo == 8u) {
    let incident = airRadiance(screenUv, worldUv, aspect, zOcc, dp, useD);
    let coverage = max(over.a, max(scr.r, max(scr.g, scr.b)));
    scr += incident * (coverage * 0.66);
    over = vec4f(over.rgb * (vec3f(1.0) + incident * 0.32), over.a);
  }

  // --- Lighting & Framing Pass ---
  if (light > 0u) {
  let segShadowReady = hasSceneSeg && dInside > 0.5;
  let hasCustomCol = u.lightColorParams.w > 0.5;
  let customCol = u.lightColorParams.xyz;
  let hasStyle = u.lightStyleParams.w > 0.5;
  let styleLightType = select(0, max(0, i32(round(u.lightStyleParams.w)) - 1), hasStyle);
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
        let viewDir = normalize(eyePos3D - pos);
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
      let pos = unprojectPos(dTuv, zScene, texSize, dp.fPxNorm);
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
      let emitReach = max(2.1, dp.zP50 * 0.85 * lvlReachScale);
      let pl = evalPointLight3D(
        depthTex, pos, normal, lightPos, eyePos3D, texSize, dp, ign, false, skyEff,
        emitReach, 0.30, mix(20.0, 44.0, wetGloss), mix(0.30, 0.78, wetGloss)
      );
      let emitVol = sampleVolumetricScatter3D(eyePos3D, pos, lightPos, emitReach, ign) * baseAmp * 0.42;
      haloContrib += emitVol * (0.35 + 0.65 * pl.shadow);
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
      let viewDir = normalize(eyePos3D - pos);
      let moonRim = pow(clamp(1.0 - max(0.0, dot(n, viewDir)), 0.0, 1.0), 2.3) * clamp(-n.y * 0.65 + 0.45, 0.0, 1.0) * (0.35 + 0.65 * moonShadow);
      let moonWetSpec = select(0.0, pow(max(0.0, dot(n, normalize(skyDirVec + viewDir))), 42.0) * wetGloss * moonShadow * 0.34, wetGloss > 0.01);
      let moonShade = mix(vec3f(0.92, 0.95, 1.0), vec3f(0.60, 0.68, 0.84), clamp((moonCast * 0.62 + (1.0 - moonDiff) * 0.16) * lvlShadeScale, 0.0, 0.78));
      ambient *= mix(vec3f(1.0), moonShade, clamp(ds * 0.40 * lvlShadeScale, 0.0, 0.78));
      relight += moonKeyCol * ((moonDiff * moonShadow * 0.24 + moonRim * 0.32) * select(1.0, styleDyn.z * lvlKeyScale, hasStyle) * ds);
      scr = addScreen(scr, moonRimCol, clamp((moonRim * 0.15 + moonWetSpec) * select(1.0, styleDyn.z, hasStyle) * ds, 0.0, 0.30));
    }
    over = blendOver(over, moonWashCol, clamp(strength * pulse, 0.0, 0.24));
  } else if (light == 6u) { // vignette: smooth cinema anamorphic lens falloff
    let center = mix(vec2f(0.5), clamp(dp.subjectUv, vec2f(0.20), vec2f(0.80)), 0.35 * ds);
    let d = length((screenUv - center) * vec2f(1.12, 1.0));
    let vig = pow(smoothstep(0.30, 0.88, d), 1.35) * 0.52;
    ambient *= mix(vec3f(1.0), vec3f(0.42, 0.44, 0.50), vig);
    over = blendOver(over, vec3f(0.0), vig * 0.42);
  } else if (light == 7u && !hasBaseTex) { // film_grain overlay fallback
    let g = filmGrain(screenUv * res, t);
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
    // Pixel centers are half-integers. Sample a full cycle every three rows.
    let line = 0.5 - 0.5 * cos((screenUv.y * res.y - 0.5) * 2.0943951);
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
      var spotShadow = 1.0;
      if (lit > 0.01 && skyEff < 0.94) {
        spotShadow = mix(1.0, sampleSoftShadow(depthTex, pos, n, spotToLight, texSize, dp, ign, segShadowReady, true), 0.86 * ds);
      }
      let spotWetSpec = select(0.0, pow(max(0.0, dot(n, normalize(normalize(spotToLight) + normalize(eyePos3D - pos)))), 42.0) * wetGloss * lit * spotShadow * 0.28, wetGloss > 0.01);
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
      let isLocalEmitter = u.layerParams.y > 3.5;
      let isDirType = styleLightType == 4;
      let isSpotType = styleLightType == 2;
      let isAreaType = styleLightType == 3;
      let warmBias = clamp(keyCol.r - keyCol.b, -0.6, 0.6) * 0.5 + 0.5;

      if (isDirType) {
        // Directional key (sun/moon/distant beam): parallel 3D rays steered by anchor with uniform cast shadows.
        let elev = clamp(1.0 - center.y * 1.12, 0.08, 0.96);
        let dirVec = normalize(vec3f((center.x - 0.5) * 2.35, -elev, -0.45));
        let ndotl = max(0.0, dot(normal, dirVec));
        let wrapN = clamp((dot(normal, dirVec) + 0.24) / 1.24, 0.0, 1.0);
        let shadowReach = min(max(dp.zP50 * 1.15, 4.5), 10.5);
        let castShadow = select(
          1.0,
          sampleSoftShadow(depthTex, pos, normal, dirVec * shadowReach, texSize, dp, ign, segShadowReady, false),
          skyEff < 0.94
        );
        let viewDir = normalize(eyePos3D - pos);
        let halfVec = normalize(dirVec + viewDir);
        let spec = pow(max(0.0, dot(normal, halfVec)), mix(24.0, 48.0, wetGloss)) * mix(specGain, specGain * 1.75, wetGloss);
        let rim = pow(clamp(1.0 - abs(normal.z), 0.0, 1.0), 2.2) * (0.28 + 0.72 * castShadow);
        let totalShade = clamp((1.0 - castShadow) * (1.0 - skyEff) * 0.74 + (1.0 - wrapN) * 0.34 + (1.0 - ao) * 0.52, 0.0, shadeCap);
        let deepShadowCol = mix(vec3f(0.36, 0.42, 0.54), vec3f(0.42, 0.45, 0.54), warmBias);
        ambient *= mix(vec3f(1.0), mix(vec3f(1.0), deepShadowCol, totalShade), clamp(ambAmt * ds, 0.0, 0.84));
        let irradiance = (0.14 + 0.86 * ndotl) * castShadow * ao * energy * (1.0 - skyEff * 0.70);
        relight += keyCol * ((irradiance * keyGain + rim * energy * (keyGain * 0.36)) * ds);
        let specAmt = spec * castShadow * energy * ds * (1.0 - skyEff);
        if (specAmt > 0.002) {
          scr = addScreen(scr, specTint, clamp(specAmt, 0.0, 0.36));
        }
      } else {
        let lightTexUv = containUv(center, res, texSize).xy;
        let sampledAnchorZ = decodeDepthFast(depthTex, lightTexUv, dp).x;
        let rawAnchorZ = select(
          select(dp.warmAnchor.z, sampledAnchorZ, dp.warmAnchor.w < 0.35),
          select(sampledAnchorZ, layerAnchor.w, layerAnchor.w > 0.05),
          hasCustomAnchor
        );
        let pullFrac = clamp(0.18 + dyn.w, 0.06, 0.36);
        // True midground/object emitter placement: keep emit-mode lights near the object's real depth so
        // foreground characters closer than the emitter get dramatic back-rims instead of being front-washed.
        let stdLightZ = max(0.28, rawAnchorZ - max(0.26, rawAnchorZ * pullFrac));
        let emitLightZ = max(0.25, rawAnchorZ - min(0.22, rawAnchorZ * 0.06));
        let lightZ = select(stdLightZ, emitLightZ, isLocalEmitter);
        let lightPos = unprojectPos(lightTexUv, lightZ, texSize, dp.fPxNorm);
        let typeReach = select(select(1.0, 1.38, isAreaType), 1.15, isSpotType);
        let typeWrap = select(0.20, 0.42, isAreaType);
        let typeSpecPow = select(mix(22.0, 44.0, wetGloss), mix(12.0, 24.0, wetGloss), isAreaType);
        let typeSpecGain = select(specGain, specGain * 0.62, isAreaType);
        let pl = evalPointLight3D(
          depthTex, pos, normal, lightPos, eyePos3D, texSize, dp, ign, segShadowReady, skyEff,
          max(1.5, dp.zP50 * 0.68 * reachMul * typeReach), typeWrap, typeSpecPow, mix(typeSpecGain, typeSpecGain * 1.75, wetGloss)
        );
        var cone = 1.0;
        if (isSpotType) {
          let aimUv = mix(dp.subjectUv, vec2f(center.x, min(0.92, center.y + 0.34)), smoothstep(0.08, 0.22, length(center - dp.subjectUv)));
          let aimTexUv = containUv(aimUv, res, texSize).xy;
          let aimPos = unprojectPos(aimTexUv, max(0.4, dp.subjectZ), texSize, dp.fPxNorm);
          let spotAxis = normalize(aimPos - lightPos);
          let toFrag = normalize(pos - lightPos);
          cone = smoothstep(0.76, 0.94, dot(toFrag, spotAxis));
        }

        let effFalloff = pl.falloff * cone;
        let castWeight = select(0.78, 0.56, isAreaType);
        let castShadow = (1.0 - pl.shadow) * smoothstep(0.01, 0.24, effFalloff + 0.14) * (1.0 - skyEff);
        let attachedShadow = (1.0 - pl.wrapNdotL) * smoothstep(0.06, 0.70, effFalloff) * select(0.44, 0.28, isAreaType);
        let totalShade = clamp(castShadow * castWeight + attachedShadow * (0.45 + 0.55 * pl.shadow) + (1.0 - ao) * 0.66, 0.0, shadeCap);

        let baseFarFill = mix(vec3f(0.80, 0.84, 0.92), vec3f(0.85, 0.88, 0.94), warmBias);
        let farFillCol = select(baseFarFill, vec3f(0.94, 0.95, 0.98), isLocalEmitter || isAreaType);
        let deepShadowCol = mix(vec3f(0.32, 0.38, 0.50), vec3f(0.38, 0.42, 0.52), warmBias);
        let farAmbient = mix(farFillCol, vec3f(1.0), clamp(effFalloff * 1.35 * min(1.2, energy), 0.0, 1.0));
        let shadowTint = mix(vec3f(1.0), deepShadowCol, totalShade);
        let effAmbAmt = clamp(ambAmt * select(1.0, 1.18, isSpotType) * select(1.0, 0.78, isAreaType) * ds, 0.0, 0.86);
        ambient *= mix(vec3f(1.0), farAmbient * shadowTint, effAmbAmt);

        let diffuseTerm = select(0.14 + 0.86 * pl.ndotl, 0.26 + 0.74 * pl.wrapNdotL, isAreaType);
        let irradiance = diffuseTerm * effFalloff * pl.shadow * ao * energy;
        let rimLight = pl.rim * cone * energy;
        // Subtle normal-aware room bounce on shadowed undersides for richer 3D modeling.
        let bounceAmt = (1.0 - pl.ndotl) * clamp(-normal.y * 0.45 + 0.55, 0.0, 1.0) * effFalloff * ao * energy * select(0.08, 0.16, isAreaType);
        relight += keyCol * ((irradiance * keyGain + rimLight * (keyGain * 0.42) + bounceAmt * keyGain) * ds);
        let floorLift = irradiance * 0.075 * keyGain * ds;
        let specAmt = pl.spec * effFalloff * pl.shadow * energy * ds;
        // For emit-mode objects, weight the core glow to the emitter's depth so it illuminates the object cleanly without washing foreground silhouettes.
        let depthCoreMatch = select(1.0, 0.30 + 0.70 * exp(-abs(zOcc - rawAnchorZ) * 0.45), isLocalEmitter);
        let coreRadius = 0.18 * mix(1.0, reachMul, 0.4) * select(1.0, 1.45, isAreaType);
        let coreGlow = invSmooth(0.0, coreRadius, dist2D) * coreAmt * energy * (0.25 + 0.75 * pl.shadow) * depthCoreMatch;
        scr = addScreen(scr, keyCol, clamp(floorLift + coreGlow, 0.0, 0.42));
        if (specAmt > 0.002) {
          scr = addScreen(scr, specTint, clamp(specAmt, 0.0, 0.38));
        }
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

    let isIndoorEnv = styleLightType == 5;
    let isPortalEmitter = u.layerParams.y > 3.5;
    let skyDomeCol = mix(envCol * 0.92 + vec3f(0.06, 0.08, 0.12), vec3f(0.09, 0.15, 0.29), nightAmt * 0.78);
    let isTimeShift = motionId == 10 || motionId == 11;
    let nightExpMin = select(selectLevel(styleLevel, 0.76, 0.88, 0.52, 0.90), 0.42, isTimeShift);
    let nightExposure = mix(1.04, nightExpMin, nightAmt);
    let groundBounceCol = select(
      mix(
        mix(vec3f(0.76, 0.76, 0.80), envCol * 0.72 + vec3f(0.28), 0.50),
        vec3f(0.46, 0.54, 0.68),
        nightAmt
      ),
      mix(vec3f(0.84, 0.82, 0.80), envCol * 0.65 + vec3f(0.35), 0.55),
      isIndoorEnv
    );

    if (useD) {
      let pos = unprojectPos(dTuv, zOcc, texSize, dp.fPxNorm);
      let n = normalCached;
      let ao = aoCached;
      // Overhead directional sun/moon vector (outdoor) or room/window portal vector (indoor).
      let outdoorDir = normalize(vec3f((sunUv.x - 0.5) * 2.15, -(0.92 - sunUv.y * 0.95), -0.46));
      let indoorDir = normalize(vec3f((sunUv.x - 0.5) * 2.25, -(0.68 - sunUv.y * 0.85), select(-0.55, -0.35, isPortalEmitter)));
      let envDir = select(outdoorDir, indoorDir, isIndoorEnv);
      let ndotl = max(0.0, dot(n, envDir));
      let wrapSun = clamp((dot(n, envDir) + select(0.22, 0.36, isIndoorEnv)) / select(1.22, 1.36, isIndoorEnv), 0.0, 1.0);
      let upHemisphere = clamp(-n.y * 0.65 + 0.35, 0.0, 1.0);
      let shadowReach = select(min(max(dp.zP50 * 1.15, 4.5), 10.0), min(max(dp.zP50 * 0.85, 3.0), 6.5), isIndoorEnv);
      let effSky = select(skyEff, 0.0, isIndoorEnv);
      let castShadow = select(
        1.0,
        sampleSoftShadow(depthTex, pos, n, envDir * shadowReach, texSize, dp, ign, segShadowReady, false),
        effSky < 0.94
      );
      let effectiveSun = castShadow * select(cloudVis, 1.0, isIndoorEnv);
      let inShadow = clamp((1.0 - effectiveSun) * (1.0 - effSky) * select(0.78, 0.60, isIndoorEnv) + (1.0 - wrapSun) * 0.34 + (1.0 - ao) * select(0.48, 0.58, isIndoorEnv), 0.0, 0.90);

      // Hemisphere ambient + time-of-day exposure + directional cast shadow darkening.
      let hemiTint = mix(groundBounceCol, mix(vec3f(1.0), envCol * 0.95 + vec3f(0.12), select(0.55, 0.42, isIndoorEnv)), upHemisphere);
      let shadowMul = mix(vec3f(1.0), mix(vec3f(0.52, 0.56, 0.66), vec3f(0.40, 0.47, 0.62), nightAmt), inShadow * shadowDepth);
      let envAmbient = hemiTint * shadowMul * mix(1.0, nightExposure, ambContrast * select(0.92, 0.65, isIndoorEnv));
      // Sky pixels shift cleanly toward time-of-day sky dome (outdoor only; indoor suppresses sky dome grading).
      let skyGrade = mix(vec3f(1.0), mix(envCol * 0.96 + vec3f(0.12), vec3f(0.52, 0.62, 0.82), nightAmt), clamp(ambContrast * 0.55, 0.0, 0.65));
      ambient *= mix(mix(vec3f(1.0), envAmbient, clamp(ambContrast * ds, 0.0, 0.88)), skyGrade, effSky);

      // Directional relight + rim + specular sheen (softer ceiling/wall bounce for indoor).
      let viewDir = normalize(eyePos3D - pos);
      let halfVec = normalize(envDir + viewDir);
      let spec = pow(max(0.0, dot(n, halfVec)), mix(select(24.0, 16.0, isIndoorEnv), 48.0, wetGloss)) * mix(specGain, specGain * 1.75, wetGloss);
      let topRim = pow(clamp(1.0 - abs(n.z), 0.0, 1.0), 2.2) * upHemisphere * (0.30 + 0.70 * effectiveSun);
      let directKey = (select(0.12, 0.18, isIndoorEnv) + select(0.88, 0.82, isIndoorEnv) * ndotl) * effectiveSun * ao * energy * (1.0 - effSky * 0.75);
      let skyTopFill = upHemisphere * ao * energy * mix(0.22, 0.30, nightAmt) * (0.45 + 0.55 * select(cloudVis, 1.0, isIndoorEnv));
      let roomBounce = select(0.0, (1.0 - upHemisphere) * ao * energy * 0.18, isIndoorEnv);
      relight += envCol * ((directKey * keyGain + (skyTopFill + roomBounce) * keyGain * 0.65 + topRim * keyGain * 0.42) * ds);

      // Subtle overhead horizon/sky glow & aerial perspective at far depths (outdoor only; indoor gets soft portal halo).
      let farFactor = smoothstep(dp.subjectZ * 0.9, max(dp.zP90, dp.subjectZ + 1.0), zOcc);
      let topGrad = select(invSmooth(0.0, 0.78, worldUv.y) * (0.14 + 0.22 * skyEff + 0.14 * farFactor), 0.0, isIndoorEnv);
      let sunHalo = invSmooth(0.0, select(0.55, 0.42, isIndoorEnv), length((worldUv - sunUv) * vec2f(aspect * 0.85, 1.0))) * (select(0.14, 0.11, isIndoorEnv) * energy * select(cloudVis, 1.0, isIndoorEnv)) * select(0.35 + 0.65 * max(skyEff, farFactor), 0.65, isIndoorEnv);
      let specAmt = spec * effectiveSun * energy * ds * (1.0 - effSky);
      let nightVeil = select(clamp((farFactor * 0.10 + skyEff * 0.12) * nightAmt * ambContrast, 0.0, 0.14), 0.0, isIndoorEnv);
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
  } else if (light == 13u) { // Flashback memory grade: dreamy highlight halation + soft oval memory vignette
    let dyn = evalLightDynamics(t, shotProgress, shotSeed, lightCueT, select(1, styleMotion, hasStyle));
    let centered = (screenUv - vec2f(0.5)) * vec2f(aspect * 0.84, 1.04);
    let r = length(centered);
    let memVig = smoothstep(0.34, 0.92, r);
    ambient *= mix(vec3f(1.0), vec3f(0.58, 0.50, 0.42), memVig * 0.76);
    let glowTint = select(vec3f(1.0, 0.90, 0.74), customCol, hasCustomCol);
    let borderBloom = smoothstep(0.22, 0.88, r) * 0.075 + invSmooth(0.0, 0.62, r) * 0.055;
    scr = addScreen(scr, glowTint, clamp(borderBloom * dyn.z, 0.0, 0.24));
  }
  }

  return LayerOut(vec4f(over.rgb, clamp(over.a, 0.0, 1.0)), scr, relight, ambient);
}

fn applyLayerToBase(base: vec4f, lo: LayerOut, weight: f32, origRgb: vec3f, baseIsLinear: bool) -> vec4f {
  return composeRadiance(base, lo, weight, origRgb, baseIsLinear, vec3f(0.0), 0.0);
}

fn composeRadiance(base: vec4f, lo: LayerOut, weight: f32, origRgb: vec3f, baseIsLinear: bool,
                   focused: vec3f, ambientShare: f32) -> vec4f {
  let w = clamp(weight, 0.0, 1.0);
  let origLuma = dot(origRgb, vec3f(0.299, 0.587, 0.114));
  let baseLin = select(srgbToLinear(base.rgb), max(base.rgb, vec3f(0.0)), baseIsLinear);
  let origLin = srgbToLinear(origRgb);
  let origLinLuma = dot(origLin, vec3f(0.2126, 0.7152, 0.0722));
  // Protect bright artwork highlights & painted practical lights from ambient/dark-veil crushing.
  let hiProtect = smoothstep(0.60, 0.94, origLuma);
  let effAmb = mix(lo.ambient, vec3f(1.0), hiProtect * 0.72);
  // Each emitter shades the same focused albedo. Share ambient attenuation while
  // adding direct radiance without multiplying earlier lights into the next one.
  let sharedLighting = ambientShare > 0.0;
  let reference = select(baseLin, focused, sharedLighting);
  let share = select(1.0, ambientShare, sharedLighting);
  var lin = baseLin + reference * (effAmb - vec3f(1.0)) * (w * share);
  let albedoRef = select(max(baseLin, origLin * 0.72), focused, sharedLighting);
  let albedoFloor = vec3f(0.0025) * smoothstep(0.006, 0.055, max(origRgb.r, max(origRgb.g, origRgb.b)));
  lin += (albedoRef + albedoFloor) * lo.relight * w;

  let overA = clamp(lo.over.a * w, 0.0, 1.0);
  if (overA > 0.0005) {
    let overCol = lo.over.rgb / max(1e-4, lo.over.a);
    let overLuma = dot(overCol, vec3f(0.299, 0.587, 0.114));
    let darkVeilDamp = select(1.0, 1.0 - hiProtect * 0.58, overLuma < 0.42);
    let shadowKeep = select(1.0, mix(0.62, 1.0, smoothstep(0.006, 0.09, origLinLuma)), overLuma >= 0.42);
    let effOverA = overA * darkVeilDamp * shadowKeep;
    lin = srgbToLinear(overCol) * effOverA + lin * (1.0 - effOverA);
  }
  let scr = clamp(lo.screen * w, vec3f(0.0), vec3f(1.0));
  if (max(scr.r, max(scr.g, scr.b)) > 0.0005) {
    lin += srgbToLinear(scr) * 1.15;
  }
  return vec4f(max(lin, vec3f(0.0)) * base.a, base.a);
}

fn flattenLayerOverlay(lo: LayerOut) -> vec4f {
  let scrA = max(lo.screen.r, max(lo.screen.g, lo.screen.b));
  let rgb = clamp(lo.over.rgb + lo.screen * (vec3f(1.0) - lo.over.rgb), vec3f(0.0), vec3f(1.0));
  let a = clamp(lo.over.a + scrA * (1.0 - lo.over.a), 0.0, 1.0);
  return vec4f(rgb, a);
}
`;

const WGSL_ENTRY_POINTS = /* wgsl */ `
// Entry 1: Transparent overlays can discard all still and depth sampling branches.
override OVERLAY_ONLY: bool = false;
fn fsMain(in: VSOut) -> vec4f {
  let uv = in.uv;
  let res = u.timeParams.xy;
  let t = max(0.0, u.timeParams.z);
  let backT = max(0.0, u.timeParams.w);
  let fadeMix = clamp(u.mixParams.x, 0.0, 1.0);
  let shotSeed = u.mixParams.y;
  let backShotSeed = u.mixParams.z;
  let texMode = select(u.mixParams.w, 0.0, OVERLAY_ONLY);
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

  var frontDp = frontDepthParams();
  if (OVERLAY_ONLY) {
    let frontOrbit = u.camera3dParams.xy;
    let emptyPx = emptyParallax(frontDp);
    let frontLayer = renderLayer(
      uv, res, t, cueT, lightCueT, atmo, light, u.cam, camAngle,
      shotSeed, false, backDepthTex, backBgTex, backNormalAoTex, u.texSizes.xy, frontDp, u.layerAnchor, 0.0, 0.0, false, false, emptyPx, frontOrbit, camBlur
    );
    let frontOut = flattenLayerOverlay(frontLayer);
    if (fadeMix < 1.0) {
      let backDp = backDepthParams();
      let backLayer = renderLayer(
        uv, res, backT, backCueT, backLightCueT, backAtmo, backLight, u.backCam, backCamAngle,
        backShotSeed, false, backDepthTex, backBgTex, backNormalAoTex, u.texSizes.xy, backDp, vec4f(0.0), 0.0, 0.0, false, false, emptyParallax(backDp), u.camera3dParams.zw, backCamBlur
      );
      return mix(flattenLayerOverlay(backLayer), frontOut, fadeMix);
    }
    return frontOut;
  }
  let hasBaseTex = texMode >= 0.5;
  let isDissolveTex = texMode >= 1.5;
  let frontHasSceneSeg = hasBaseTex && u.pointerExtra.w > 0.5;

  let frontTexSize = select(u.texSizes.xy, u.texSizes.zw, isDissolveTex);
  frontDp.texSize = frontTexSize;
  let frontOrbit = u.camera3dParams.xy;
  let backOrbit = u.camera3dParams.zw;
  var frontLayer: LayerOut;
  var frontOut: vec4f;
  if (isDissolveTex) {
    let frontRes = sampleScene(
      frontTex, frontDepthTex, frontBgTex, frontTexSize, uv, res, u.cam, camAngle, camBlur, rackActive,
      t, cueT, lightCueT, atmo, light, shotSeed, frontDp, true, frontHasSceneSeg, frontOrbit, true
    );
    frontLayer = renderLayer(
      uv, res, t, cueT, lightCueT, atmo, light, u.cam, camAngle,
      shotSeed, true, frontDepthTex, frontBgTex, frontNormalAoTex, frontTexSize, frontDp, u.layerAnchor, 0.0, 0.0, false, frontHasSceneSeg, frontRes.px, frontOrbit, camBlur
    );
    let frontBaseLin = vec4f(srgbToLinear(frontRes.color.rgb), frontRes.color.a);
    let litFront = applyCursorLight(
      applyLayerToBase(frontBaseLin, frontLayer, 1.0, frontRes.color.rgb, true).rgb, uv, res, frontTexSize,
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
      shotSeed, hasBaseTex, backDepthTex, backBgTex, backNormalAoTex, frontTexSize, frontDp, u.layerAnchor, 0.0, 0.0, false, frontHasSceneSeg, basePx, frontOrbit, camBlur
    );
    if (hasBaseTex) {
      let baseLin = vec4f(srgbToLinear(baseColor.rgb), baseColor.a);
      let litFront = applyCursorLight(
        applyLayerToBase(baseLin, frontLayer, 1.0, baseColor.rgb, true).rgb, uv, res, frontTexSize,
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
        backT, backCueT, backLightCueT, backAtmo, backLight, backShotSeed, backDp, true, false, backOrbit, true
      );
      backColor = backRes.color;
      backPx = backRes.px;
    }
    let backLayer = renderLayer(
      uv, res, backT, backCueT, backLightCueT, backAtmo, backLight, u.backCam, backCamAngle,
      backShotSeed, hasBaseTex, backDepthTex, backBgTex, backNormalAoTex, u.texSizes.xy, backDp, vec4f(0.0), 0.0, 0.0, false, false, backPx, backOrbit, backCamBlur
    );
    var backOut = flattenLayerOverlay(backLayer);
    if (isDissolveTex) {
      let backLin = vec4f(srgbToLinear(backColor.rgb), backColor.a);
      let litBack = applyCursorLight(
        applyLayerToBase(backLin, backLayer, 1.0, backColor.rgb, true).rgb, uv, res, u.texSizes.xy, backDepthTex, backBgTex, backNormalAoTex, backDp, u.backCam, backCamAngle, backPx, false, backOrbit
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
  return out;
}

// The cached actor matte stores cutout and erase coverage independently.

// In fsBase the otherwise unused front bindings hold the SAM map and LaMa
// plate. The base pass also borrows the air-light slots for actor depths.
fn compositeActors(base: SceneResult, uv: vec2f, dp: DepthParams) -> SceneResult {
  let count = i32(u.airControl.x);
  let mode = i32(u.airControl.y);
  let ai = u.airControl.z > 0.5;
  let res = u.timeParams.xy;
  let orbit = u.camera3dParams.xy;
  let world = cameraUv(uv, u.cam, u.camExtra.x, res.x / res.y, dp, orbit);
  let origin = containUv(world, res, dp.texSize).xy;
  let shift = viewDisplacement(origin, res, dp.texSize, dp, u.cam, orbit);
  let motion = smoothstep(0.0, 1.5, length(shift * dp.texSize));
  if (mode == 0 && motion == 0.0) { return base; }
  let pivot = depthPivot(dp);
  let span = max(dp.invMax - dp.invMin, 1e-4);
  var fgUv = origin;
  var fgD = 0.0;
  var coverage = 0.0;
  // Inverse-project each distinct actor plane independently. In particular
  // the foreground can advance *outside* its original depth silhouette.
  for (var i = 0; i < count; i++) {
    let d = u.airLights[i / 4][i % 4];
    let q = mirrorClampUv(origin + shift * (d - pivot));
    let seg = textureSampleLevel(frontTex, texSampler, q, 0.0);
    let a = seg.g;
    if (a <= 0.001) { continue; }
    if (count > 1 && abs(seg.r - d * a) > 0.004) { continue; }
    if (a > coverage) {
      fgUv = q;
      fgD = d;
      coverage = a;
    }
    if (coverage > 0.995) { break; }
  }
  var result = base;
  if (mode == 1) {
    result.color = vec4f(vec3f(coverage), base.color.a);
    return result;
  }
  let fgZ = 1.0 / max(0.00667, dp.invMin + fgD * span);
  if (coverage > 0.995 && mode == 0) {
    let rgb = textureSampleLevel(backTex, texSampler, fgUv, 0.0).rgb;
    result.color = vec4f(mix(base.color.rgb, rgb, motion), base.color.a);
    result.px = ParallaxSample(fgUv, base.px.inside, mix(base.px.zScene, fgZ, motion), 0.0, true, false);
    return result;
  }

  // Solve background projection using propagated *background* depth only.
  // The original still's depth at an uncovered pixel belongs to the actor.
  var bgD = clamp((1.0 / max(dp.zP90, 0.15) - dp.invMin) / span, 0.0, 1.0);
  var bgUv = mirrorClampUv(origin + shift * (bgD - pivot));
  let probe = textureSampleLevel(backBgTex, texSampler, bgUv, 0.0);
  if (probe.a > 0.006) {
    bgD = clamp((probe.a * 255.0 - 2.0) / 253.0, 0.0, 1.0);
    bgUv = mirrorClampUv(origin + shift * (bgD - pivot));
  }
  let originalSeg = textureSampleLevel(frontTex, texSampler, bgUv, 0.0);
  let hidden = originalSeg.g;
  let old = textureSampleLevel(frontTex, texSampler, base.px.tuv, 0.0);
  let support = select(0.0, max(originalSeg.b, old.b), count > 0);
  if (mode == 0 && support < 0.001 && coverage < 0.001) { return base; }
  let bg = textureSampleLevel(backBgTex, texSampler, bgUv, 0.0);
  var clean = bg.rgb;
  var valid = bg.a > 0.006;
  var plateWeight = 0.0;
  if (ai) {
    // Deep inside a wide mask the standard fill can run out of depth seeds.
    // The AI color can still cover the hole using the far-plane estimate.
    let plate = textureSampleLevel(frontDepthTex, texSampler, bgUv, 0.0);
    plateWeight = plate.a;
    // A depth map can miss a strand entirely. Override the original color
    // even when the propagated depth looks valid at that SAM pixel.
    if (support > 0.001 || !valid) { clean = mix(clean, plate.rgb, plate.a); }
    valid = valid || plate.a > 0.5;
  }
  if (mode == 2) {
    result.color = vec4f(select(vec3f(0.16, 0.02, 0.12), clean, valid), base.color.a);
    return result;
  }
  let erase = smoothstep(0.01, 0.98, support);
  let reveal = erase * (1.0 - coverage) * motion;
  if (mode == 3) {
    let tint = select(mix(vec3f(1.0, 0.60, 0.08), vec3f(0.0, 1.0, 0.90), plateWeight),
                      vec3f(1.0, 0.1, 0.45), !valid);
    result.color = vec4f(mix(base.color.rgb * 0.55, tint, reveal), base.color.a);
    return result;
  }
  let fg = textureSampleLevel(backTex, texSampler, fgUv, 0.0).rgb;
  let under = mix(base.color.rgb, clean, select(0.0, erase, valid));
  let composite = linearToSrgb(mix(srgbToLinear(under), srgbToLinear(fg), coverage));
  result.color = vec4f(mix(base.color.rgb, composite, motion), base.color.a);
  // Keep focus, atmospheric depth tests and tracked effects on the winning
  // surface. Never interpolate a source coordinate through the depth cliff.
  if (coverage >= 0.5) {
    result.px = ParallaxSample(fgUv, base.px.inside, fgZ, 0.0, true, false);
  } else if (valid && erase >= 0.5) {
    let bgZ = 1.0 / max(0.00667, dp.invMin + bgD * span);
    // Extend the adjacent visible mask into the reveal. Sampling the source
    // at bgUv would stamp the old actor back into rain, fog and lighting.
    let oldD = originalSeg.r / max(hidden, 0.001);
    let outside = mirrorClampUv(origin + shift * (oldD - pivot));
    let maskUv = select(bgUv, outside, hidden > 0.45);
    result.px = ParallaxSample(maskUv, base.px.inside, bgZ, 0.0, true, true);
  }
  return result;
}

// Entry 2 (Unified SAM Layer Pass 1): Base still with 3D parallax, camera shake CA, optical rack-focus + MRT parallax cache.
@fragment
fn fsBase(in: VSOut) -> BaseOut {
  var dp = frontDepthParams();
  let res = u.timeParams.xy;
  let t = max(0.0, u.timeParams.z);
  let lens = u.transitionParams.z > 0.5;
  if (lens) { dp.focusZ = 0.0; }
  var baseRes = sampleScene(
    backTex, backDepthTex, backBgTex, u.texSizes.xy, in.uv, res, u.cam, u.camExtra.x,
    select(u.camExtra.y, 0.0, lens), select(u.cueParams.z, 0.0, lens),
    t, max(0.0, u.cueParams.x), u.lightningParams.x, 0u, 0u, u.mixParams.y, dp, false, false, u.camera3dParams.xy, true
  );
  if (baseRes.color.a > 0.5 && (u.airControl.x > 0.0 || u.airControl.y > 0.0)) {
    baseRes = compositeActors(baseRes, in.uv, dp);
  }
  var alpha = baseRes.color.a;
  if (lens) {
    // The intermediate HDR alpha holds signed blur, negative in front of
    // the focal plane. Keep the letterbox sentinel well outside [-1,1]
    // so even a small bilinear contribution triggers a nearest lookup.
    let z = max(baseRes.px.zScene, 0.1);
    let lensParams = computeOpticalCoc(z, frontDepthParams(), u.camExtra.y);
    let signedCoc = select(lensParams.x, -lensParams.x, 1.0 / z > lensParams.y);
    alpha = select(256.0, clamp(signedCoc, -1.0, 1.0), alpha > 0.5);
  }
  return BaseOut(vec4f(srgbToLinear(baseRes.color.rgb), alpha), packParallaxData(baseRes.px, in.uv));
}

// Half of a two-ring aperture for previews. The mirrored taps complete
// four samples on the inner disk and twelve on the outer annulus.
const LENS_RING8 = array<vec2f, 8>(
  vec2f(0.35, 0.0), vec2f(0.0, 0.35),
  vec2f(0.763, 0.204), vec2f(0.559, 0.559), vec2f(0.204, 0.763),
  vec2f(-0.204, 0.763), vec2f(-0.559, 0.559), vec2f(-0.763, 0.204)
);

// Layer-Separated Optical DoF (Depth+Normal LDI):
// - Far-field blur gathers strictly from far-plane pixels (substituting clean native-res LDI background behind
//   foreground occluders so sharp foreground edges NEVER bleed into blurry backgrounds or form sharp halo rings).
// - Near-field blur gathers premultiplied foreground coverage so out-of-focus shoulders/hair soften naturally over sharp backgrounds.
@fragment
fn fsLens(in: VSOut) -> @location(0) vec4f {
  let coord = vec2i(in.pos.xy);
  let hi = vec2i(textureDimensions(backTex)) - 1;
  let center = textureLoad(backTex, coord, 0);
  if (center.a > 1.5) { return vec4f(0.0); }
  let radius = 6.5 * lensResolutionScale(u.timeParams.xy);
  let signedCenterR = center.a * radius;
  let centerR = abs(signedCenterR);
  let edgeOffset = (in.uv - vec2f(0.5)) * 2.0;
  let cornerCatEye = clamp(dot(edgeOffset, edgeOffset), 0.0, 1.6);
  let invRes = vec2f(1.0) / u.timeParams.xy;
  let bgDims = textureDimensions(backBgTex);
  let hasLdiBg = bgDims.x > 4u && bgDims.y > 4u;
  let pxDims = vec2i(textureDimensions(backDepthTex)) - 1;
  let dp = frontDepthParams();
  let invSpan = max(1e-4, dp.invMax - dp.invMin);
  let zCenterPx = textureLoad(backDepthTex, clamp(coord, vec2i(0), pxDims), 0).z;

  // Inspect neighborhood for near-field (foreground) bokeh disks that can spill over this pixel.
  var nearR = max(0.0, -signedCenterR);
  for (var i = 0; i < 8; i++) {
    let delta = VOGEL16[i * 2] * (radius * 0.92);
    let c = textureGather(3, backTex, texSampler, (in.pos.xy + delta) * invRes);
    let disk = -min(min(c.x, c.y), min(c.z, c.w)) * radius;
    if (disk + 1.5 >= length(delta)) { nearR = max(nearR, disk); }
  }
  let reach = max(centerR, nearR);
  if (reach < 0.45) { return vec4f(center.rgb, 1.0); }

  let angle = 0.35 + (hash21(in.pos.xy) - 0.5) * 3.14159265 * smoothstep(2.5, 6.5, reach);
  let axis = vec2f(cos(angle), sin(angle));
  let rot = mat2x2f(axis, vec2f(-axis.y, axis.x));

  var farSum = vec3f(0.0);
  var farWeight = 0.0;
  var nearSum = vec3f(0.0);
  var nearWeight = 0.0;
  var coverage = 0.0;
  var area = 0.0;

  let small = max(u.timeParams.x, u.timeParams.y) <= 512.0;
  let pairs = select(16, 8, small);
  for (var i = 0; i < pairs; i++) {
    var point = VOGEL16[i];
    if (small) { point = LENS_RING8[i]; }
    let delta = rot * point * reach;
    let r = length(delta);
    let aperture = invSmooth(reach - 0.7, reach + 0.7, r);
    for (var side = -1; side <= 1; side += 2) {
      let pos = in.pos.xy + delta * f32(side);
      let tapCoord = clamp(vec2i(pos), vec2i(0), hi);
      var tap = textureSampleLevel(backTex, texSampler, pos * invRes, 0.0);
      if (tap.a > 1.0 || abs(tap.a - center.a) > 0.14) {
        tap = textureLoad(backTex, tapCoord, 0);
      }
      if (tap.a > 1.5) { continue; }
      area += aperture;
      let catEyeMask = 1.0 - 0.22 * cornerCatEye * max(0.0, dot(normalize(delta * f32(side) + vec2f(1e-5)), edgeOffset));
      let tapR = tap.a * radius;

      // 1) Near-field (foreground in front of focus plane) premultiplied optical disk scatter-as-gather.
      if (tapR < -0.25) {
        let tapLuma = dot(tap.rgb, vec3f(0.2126, 0.7152, 0.0722));
        let highlight = (1.0 + 0.36 * smoothstep(0.55, 1.0, tapLuma)) / (1.0 + max(0.0, tapLuma - 1.0) * 0.16);
        let disk = invSmooth(-tapR - 0.75, -tapR + 0.75, r) * catEyeMask;
        coverage += disk;
        nearSum += tap.rgb * (disk * highlight);
        nearWeight += disk * highlight;
      }

      // 2) Far-field (background behind focus plane) layer-separated gather.
      if (signedCenterR > 0.25) {
        let farDisk = invSmooth(centerR - 0.75, centerR + 0.75, r) * catEyeMask;
        if (farDisk > 0.001) {
          // Reject sharp/closer foreground occluders; substitute clean native-res LDI background behind them!
          let isCloserFg = tapR < (signedCenterR - 1.25);
          if (!isCloserFg) {
            let tapLuma = dot(tap.rgb, vec3f(0.2126, 0.7152, 0.0722));
            let highlight = (1.0 + 0.36 * smoothstep(0.55, 1.0, tapLuma)) / (1.0 + max(0.0, tapLuma - 1.0) * 0.16);
            let w = farDisk * highlight;
            farSum += tap.rgb * w;
            farWeight += w;
          } else if (hasLdiBg) {
            let pxInfo = textureLoad(backDepthTex, clamp(tapCoord, vec2i(0), pxDims), 0);
            // pxInfo.rg stores delta UV (tuv - screenUv); reconstruct true source UV before sampling backBgTex!
            let tapSrcUv = clamp(pos * invRes + pxInfo.rg, vec2f(0.0), vec2f(1.0));
            let bgSample = textureSampleLevel(backBgTex, texSampler, tapSrcUv, 0.0);
            if (bgSample.a > 0.006) {
              let dBg = clamp((bgSample.a * 255.0 - 2.0) * (1.0 / 253.0), 0.0, 1.0);
              let zBg = clamp(1.0 / max(dp.invMin + dBg * invSpan, 1e-4), 0.1, 150.0);
              if (zCenterPx <= 0.05 || zBg >= zCenterPx * 0.72) {
                let bgLin = srgbToLinear(bgSample.rgb);
                let bgLuma = dot(bgLin, vec3f(0.2126, 0.7152, 0.0722));
                let highlight = (1.0 + 0.36 * smoothstep(0.55, 1.0, bgLuma)) / (1.0 + max(0.0, bgLuma - 1.0) * 0.16);
                let w = farDisk * highlight * 0.85;
                farSum += bgLin * w;
                farWeight += w;
              }
            }
          }
        }
      }
    }
  }

  // Far-field resolve: never fall back to unblurred center.rgb when farWeight > 0 (eliminates sharp silhouette halo!).
  var outColor = center.rgb;
  if (signedCenterR > 0.25 && farWeight > 0.0001) {
    let farColor = farSum / farWeight;
    let blur = smoothstep(0.45, 1.45, centerR);
    outColor = mix(center.rgb, farColor, blur);
  }
  // Composite blurred foreground premultiplied coverage cleanly over the resolved background.
  if (nearWeight > 0.0001 && nearR > 0.45) {
    let nearColor = nearSum / nearWeight;
    let rawSpill = clamp(coverage / max(area, 1.0), 0.0, 1.0);
    let spill = smoothstep(0.10, 0.88, rawSpill);
    let nearAlpha = select(spill, mix(1.0, spill, select(0.0, 1.0, farWeight > 0.0001)), center.a < 0.0);
    outColor = mix(outColor, nearColor, nearAlpha * smoothstep(0.50, 1.65, nearR));
  }
  return vec4f(outColor, 1.0);
}

fn layerWeight(tuv: vec2f, inside: f32, hasDepth: bool, zScene: f32, layerCoc: f32, revealed: bool) -> f32 {
  let res = u.timeParams.xy;
  let atmo = u.effectIds.x;
  let light = u.effectIds.y;
  let maskMode = u.layerParams.y;
  let maskRefZ = u.layerParams.z;
  let hasMask = u.layerParams.w > 0.5;
  let isEmitterMode = maskMode > 3.5;
  let dp = frontDepthParams();
  var maskW = 1.0;
  if (maskMode > 0.5 && !isEmitterMode) {
    var sampledMaskA = 0.0;
    if (hasMask && !revealed) {
      sampledMaskA = textureSampleLevel(maskTex, texSampler, tuv, 0.0).r;
      if (layerCoc > 0.04) {
        let mScale = clamp(max(res.x, res.y) / 960.0, 0.65, 2.25);
        let mR = (vec2f(1.0) / max(vec2f(64.0), res)) * (mScale * layerCoc * 3.0);
        let mSum = textureSampleLevel(maskTex, texSampler, mirrorClampUv(tuv + vec2f( mR.x,  mR.y * 0.4)), 0.0).r
                 + textureSampleLevel(maskTex, texSampler, mirrorClampUv(tuv + vec2f(-mR.x, -mR.y * 0.4)), 0.0).r
                 + textureSampleLevel(maskTex, texSampler, mirrorClampUv(tuv + vec2f(-mR.x * 0.4,  mR.y)), 0.0).r
                 + textureSampleLevel(maskTex, texSampler, mirrorClampUv(tuv + vec2f( mR.x * 0.4, -mR.y)), 0.0).r;
        sampledMaskA = mix(sampledMaskA, (sampledMaskA + mSum) * 0.2, smoothstep(0.04, 0.55, layerCoc));
      }
    } else if (hasMask && revealed && maskMode < 1.5 && hasDepth && maskRefZ > 0.05) {
      // On revealed background pixels (e.g. reflecting pool behind a foreground character), match by depth plane.
      sampledMaskA = select(0.0, 1.0, abs(zScene - maskRefZ) < max(0.8, maskRefZ * 0.45));
    }
    let rawMask = sampledMaskA * inside;
    let supportsWrap = atmo == 3u || atmo == 6u || atmo == 7u || atmo == 11u || atmo == 12u || light == 1u || light == 3u || light == 5u || light == 8u || light == 11u || light == 12u || light == 13u;
    let rimWrap = select(0.0, smoothstep(0.04, 0.48, rawMask) * invSmooth(0.42, 0.96, rawMask) * 0.24, hasMask && supportsWrap);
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

  return maskW * clamp(u.layerParams.x, 0.0, 1.0);
}

// Dedicated fog/smoke resolve. Keep the full layer path for pairs that
// also need relighting, and share mask, density and HDR math with it.
@fragment
fn fsVolumeResolve(in: VSOut) -> @location(0) vec4f {
  let dp = frontDepthParams();
  let res = u.timeParams.xy;
  let aspect = res.x / res.y;
  let t = max(0.0, u.timeParams.z);
  let dst = loadExactTexel(backTex, in.pos.xy);
  let px = unpackParallaxAt(frontBgTex, in.pos.xy, in.uv, dp);
  let inside = max(px.inside, dst.a);
  let useD = dp.hasDepth > 0.5 && dp.depthStrength > 0.01 && px.inside > 0.5;
  let mode = u.layerParams.y;
  let seg = mode < 0.5 && u.pointerExtra.w > 0.5 && px.inside > 0.5 && !px.revealed;
  let surf = resolveSurfaceInfo(backDepthTex, px.tuv, px.zScene, px.skyScene, dp,
    useD, mode, u.layerParams.w > 0.5, seg, false, 0.0);
  let dof = useD && (u.camExtra.y > 0.001 || u.cueParams.z > 0.5 || dp.focusZ > 0.0);
  let coc = select(0.0, computeOpticalCoc(surf.zOcc, dp, u.camExtra.y).x, dof);
  let weight = layerWeight(px.tuv, inside, useD, surf.zOcc, coc, px.revealed);
  if (weight <= 0.001) { return dst; }
  let orbit = u.camera3dParams.xy;
  let world = cameraUv(in.uv, u.cam, u.camExtra.x, aspect, dp, orbit);
  let strata = computeDepthStrata(dp, mode, u.layerParams.z, surf.zOcc, useD);
  let over = volumeOver(u.effectIds.x, in.uv, world, aspect, t, dp, px.zScene,
    useD, surf.sky, strata, u.cam, orbit, u.layerAnchor);
  var rgb = dst.rgb;
  if (inside > 0.0) {
    let offset = volumeDistortion(world * vec2f(aspect, 1.0), t, surf.zOcc, dp, useD) * weight;
    if (dot(abs(offset), res) > 0.025) {
      rgb = textureSampleLevel(backTex, texSampler, clamp(in.uv + offset, vec2f(0.001), vec2f(0.999)), 0.0).rgb;
    }
  }
  let orig = textureSampleLevel(frontTex, texSampler, px.tuv, 0.0).rgb;
  let albedo = mix(orig, linearToSrgb(clamp(rgb, vec3f(0.0), vec3f(1.0))), select(smoothstep(0.04, 0.55, coc), 1.0, px.revealed));
  let layer = LayerOut(over, vec3f(0.0), vec3f(0.0), vec3f(1.0));
  return applyLayerToBase(vec4f(rgb, inside), layer, weight, albedo, true);
}

fn hasLayerDistortion(atmo: u32, light: u32) -> bool {
  return atmo == 1u || atmo == 3u || atmo == 5u || atmo == 7u || atmo == 9u || atmo == 12u
    || light == 1u || light == 2u || light == 5u || light == 8u || light == 9u;
}

// Trace a reflected view ray against the current camera's full-resolution depth.
// Return UV and confidence. Missing geometry falls back to the animated shoreline reflection.
fn traceWater(uv: vec2f, z: f32, normal: vec3f, dp: DepthParams) -> vec3f {
  let res = u.timeParams.xy;
  let origin = unprojectPos(uv, z, res, dp.fPxNorm);
  let eye = cameraEyePos3D(res, dp, u.cam, u.camera3dParams.xy);
  let ray = reflect(normalize(origin - eye), normal);
  if (ray.y >= -0.001 || ray.z <= 0.01) { return vec3f(0.0); }
  var previous = 0.0;
  var inFront = false;
  for (var i = 1; i <= 12; i++) {
    let distanceM = z * 0.025 * f32(i * i);
    let point = origin + ray * distanceM;
    let sampleUv = projectPosToUv(point, res, dp.fPxNorm);
    if (any(sampleUv <= vec2f(0.0)) || any(sampleUv >= vec2f(1.0))) { break; }
    let tap = loadExactTexel(frontBgTex, sampleUv * res);
    if (tap.w < 0.0) { break; }
    if (point.z < tap.z) {
      previous = distanceM;
      inFront = true;
    } else if (inFront) {
      var lo = previous;
      var hi = distanceM;
      for (var j = 0; j < 4; j++) {
        let mid = 0.5 * (lo + hi);
        let q = origin + ray * mid;
        let hit = loadExactTexel(frontBgTex, projectPosToUv(q, res, dp.fPxNorm) * res);
        if (q.z < hit.z) { lo = mid; } else { hi = mid; }
      }
      let hitPos = origin + ray * hi;
      let hitUv = projectPosToUv(hitPos, res, dp.fPxNorm);
      let surface = loadExactTexel(frontBgTex, hitUv * res);
      if (surface.w < 0.0) { break; }
      let edge = min(hitUv, 1.0 - hitUv);
      let confidence = invSmooth(0.015, 0.08, abs(hitPos.z - surface.z) / max(0.1, surface.z));
      return vec3f(hitUv, confidence * smoothstep(0.0, 0.05, min(edge.x, edge.y)));
    }
  }
  return vec3f(0.0);
}

// Pipeline-overridable specialization constants for fsLayer dead-branch elimination (Tint/DXC VGPR reduction).
override LAYER_ATMO_ACTIVE: bool = true;
override LAYER_LIGHT_ACTIVE: bool = true;
override LAYER_HAS_DEPTH: bool = true;

// Entry 3 (Unified SAM Layer Pass 2): Ping-pong masked & depth-occluded layer reusing fsBase's MRT parallax cache in 1 texel load.
fn fsLayerMain(in: VSOut) -> vec4f {
  let res = u.timeParams.xy;
  let aspect = res.x / max(1.0, res.y);
  let dp = frontDepthParams();
  let t = max(0.0, u.timeParams.z);
  let cueT = max(0.0, u.cueParams.x);
  let lightCueT = u.lightningParams.x;
  let shotSeed = u.mixParams.y;
  let atmo = select(0u, u.effectIds.x, LAYER_ATMO_ACTIVE);
  let light = select(0u, u.effectIds.y, LAYER_LIGHT_ACTIVE);

  let dst = loadExactTexel(backTex, in.pos.xy);
  // Read precomputed parallax UV & metric depth from fsBase's MRT (bound in frontBgTex).
  let px = unpackParallaxAt(frontBgTex, in.pos.xy, in.uv, dp);
  let tuv = px.tuv;
  let inside = max(px.inside, dst.a);

  let maskMode = u.layerParams.y;
  let maskRefZ = u.layerParams.z;
  let hasMask = u.layerParams.w > 0.5;
  // maskMode == 4.0 is 3D Emitter mode (a practical 3D light applied "inside" a light-source region radiates across the full 3D room with SAM cast shadows).
  let isEmitterMode = maskMode > 3.5;
  let hasSceneSeg = (maskMode < 0.5 || isEmitterMode) && u.pointerExtra.w > 0.5 && inside > 0.5 && !px.revealed;
  let hasDepth = LAYER_HAS_DEPTH && dp.hasDepth > 0.5 && dp.depthStrength > 0.01 && inside > 0.5;
  let needsDistort = hasLayerDistortion(atmo, light);
  let needsGrade = atmo == 9u || light == 4u || light == 7u || light == 13u;
  let layerDofActive = hasDepth && (u.camExtra.y > 0.001 || u.cueParams.z > 0.5 || dp.focusZ > 0.0);
  var zScene = select(dp.subjectZ, px.zScene, hasDepth);
  let layerNeedsZ = maskMode >= 2.5 || layerDofActive || needsDistort || atmo == 9u;
  if (hasDepth && hasSceneSeg && layerNeedsZ) {
    zScene = snapDepthWithSceneSeg(zScene, tuv, dp, 0.04);
  }

  let layerCoc = select(0.0, computeOpticalCoc(zScene, dp, u.camExtra.y).x, layerDofActive);

  let weight = layerWeight(tuv, inside, hasDepth, zScene, layerCoc, px.revealed);
  if (weight <= 0.001) { return dst; }

  var rgb = dst.rgb;
  if (inside > 0.0) {
    if (needsDistort) {
      let camUv = cameraUv(in.uv, u.cam, u.camExtra.x, aspect, dp, u.camera3dParams.xy);
      let effMaskMode = select(maskMode, 0.0, isEmitterMode);
      let dist = computeDistortion(camUv, aspect, t, cueT, lightCueT, atmo, light, 0.0, shotSeed, u.cam, dp, zScene, hasDepth, effMaskMode, maskRefZ, u.camera3dParams.xy);
      let wOff = dist.xy * weight;
      let wCa = dist.z * weight;
      let sampleUv = clamp(in.uv + wOff, vec2f(0.001), vec2f(0.999));
      // Use a subpixel threshold so slow shimmer doesn't jump at high resolutions.
      if (dot(abs(wOff), res) > 0.025 || wCa > 0.0001) {
        rgb = textureSampleLevel(backTex, texSampler, sampleUv, 0.0).rgb;
        if (wCa > 0.0001) {
          let radial = (in.uv - vec2f(0.5)) * wCa;
          rgb.r = textureSampleLevel(backTex, texSampler, clamp(sampleUv + radial, vec2f(0.001), vec2f(0.999)), 0.0).r;
          rgb.b = textureSampleLevel(backTex, texSampler, clamp(sampleUv - radial, vec2f(0.001), vec2f(0.999)), 0.0).b;
        }
      }
    }

    if (atmo == 11u) {
      let isInsideWater = maskMode > 0.5 && maskMode < 1.5;
      let waterLineY = select(0.62, clamp(u.layerAnchor.y, 0.05, 0.92), u.layerAnchor.z > 0.5);
      let rawDy = select(in.uv.y - waterLineY, max(0.004, in.uv.y - waterLineY), isInsideWater);
      if (rawDy > -0.01 || isInsideWater) {
        let dy = max(0.005, rawDy);
        let perspV = 1.0 / (dy + 0.055);
        let ripX = fbm2(vec2f(in.uv.x * aspect * 7.5 + t * 0.26, perspV * 1.4 - t * 0.85)) - 0.47;
        let waves = waterWaveGain(perspV, res.y);
        let ripY = sin(perspV * 15.0 - t * 2.4 + ripX * 5.0) * 0.5 * waves.x
          + sin(perspV * 28.0 + in.uv.x * 13.0 + t * 1.7) * 0.5 * waves.y;
        let amp = clamp(0.004 + dy * 0.024, 0.003, 0.022);
        let reflUv = vec2f(
          clamp(in.uv.x + ripX * amp * 1.8 + ripY * amp * 0.35, 0.002, 0.998),
          clamp(waterLineY - dy * 0.94 + ripY * amp * 0.85, 0.002, 0.998)
        );
        var reflGate = select(smoothstep(-0.01, 0.045, rawDy), 1.0, isInsideWater);
        if (hasDepth && !isInsideWater) {
          let nAo = sampleSceneNormalAo(backNormalAoTex, tuv, px.revealed);
          let upSurf = smoothstep(0.22, 0.66, -nAo.y) * (1.0 - smoothstep(0.25, 0.75, px.skyScene));
          reflGate *= mix(1.0, max(upSurf, 0.16), dp.depthStrength * 0.85);
        }
        if (hasSceneSeg && !isInsideWater) {
          let segTap = textureSampleLevel(maskTex, texSampler, tuv, 0.0);
          let isCharSeg = smoothstep(0.35, 0.75, segTap.g * segTap.b);
          reflGate *= (1.0 - isCharSeg * 0.92);
        }
        let fresnel = clamp(0.28 + 0.58 * pow(clamp(dy / max(0.14, 1.0 - waterLineY), 0.0, 1.0), 0.76), 0.0, 0.88);
        var reflSample = textureSampleLevel(backTex, texSampler, reflUv, 0.0).rgb;
        if (hasDepth && reflGate > 0.01 && px.skyScene < 0.5 && px.zScene > 0.05) {
          let geometry = sampleSceneNormalAo(backNormalAoTex, tuv, px.revealed).xyz;
          let up = vec3f(0.0, -1.0, 0.0);
          let normal = normalize(mix(up, geometry, 0.32 * smoothstep(0.4, 0.9, -geometry.y))
            + vec3f(ripX * 0.07, 0.0, ripY * 0.025));
          let hit = traceWater(in.uv, px.zScene, normal, dp);
          let reflected = textureSampleLevel(backTex, texSampler, hit.xy, 0.0).rgb;
          reflSample = mix(reflSample, reflected, hit.z * dp.depthStrength);
        }
        let tintedRefl = reflSample * vec3f(0.76, 0.87, 0.98);
        rgb = mix(rgb, tintedRefl, clamp(fresnel * reflGate * weight, 0.0, 0.84));
      }
    }

    if (needsGrade) {
      rgb = applyColorGrade(rgb, in.uv, res, t, atmo, light, weight, zScene, dp, hasDepth, true);
    }
  }

  let rawOrigRgb = select(vec3f(0.0), textureSampleLevel(frontTex, texSampler, tuv, 0.0).rgb, inside > 0.5);
  let defocusAlbedoMix = select(smoothstep(0.04, 0.55, layerCoc), 1.0, px.revealed);
  let origRgb = mix(rawOrigRgb, linearToSrgb(min(max(rgb, vec3f(0.0)), vec3f(1.0))), defocusAlbedoMix);
  let lo = renderLayer(
    in.uv, res, t, cueT, lightCueT, atmo, light, u.cam, u.camExtra.x, shotSeed,
    true, backDepthTex, backBgTex, backNormalAoTex, u.texSizes.xy, dp, u.layerAnchor, select(maskMode, 0.0, isEmitterMode), maskRefZ, select(hasMask, false, isEmitterMode), hasSceneSeg, px, u.camera3dParams.xy, u.camExtra.y
  );
  let ambientShare = u.mixParams.z;
  var focused = vec3f(0.0);
  var albedo = origRgb;
  if (ambientShare > 0.0) {
    focused = loadExactTexel(frontNormalAoTex, in.pos.xy).rgb;
    albedo = linearToSrgb(clamp(focused, vec3f(0.0), vec3f(1.0)));
  }
  let composited = composeRadiance(vec4f(max(rgb, vec3f(0.0)), max(inside, dst.a)), lo, weight,
                                  albedo, true, focused, ambientShare);
  return vec4f(composited.rgb, max(composited.a, dst.a));
}

@fragment
fn fsLayer(in: VSOut) -> @location(0) vec4f {
  return fsLayerMain(in);
}

// Reject changing radiance and clamp to the current
// cross-neighborhood so the previous frame cannot leave a bright trail.
@fragment
fn fsTemporal(in: VSOut) -> @location(0) vec4f {
  let c = vec2i(in.pos.xy);
  let hi = vec2i(textureDimensions(backTex)) - 1;
  let now = textureLoad(backTex, c, 0);
  var old: vec4f;
  if (u.transitionParams.x > 0.5) {
    // The maps store source UV minus screen UV. Invert the previous mapping locally.
    let current = textureLoad(backDepthTex, c, 0);
    if (current.w < 0.0) { return now; }
    let source = in.uv + current.xy;
    var uv = in.uv;
    for (var i = 0; i < 3; i++) {
      uv = source - textureSampleLevel(frontDepthTex, texSampler, uv, 0.0).xy;
    }
    if (any(uv <= vec2f(0.0)) || any(uv >= vec2f(1.0))) { return now; }
    let priorMap = textureSampleLevel(frontDepthTex, texSampler, uv, 0.0);
    if (priorMap.w < 0.0 || abs(priorMap.w - current.w) > 0.15 ||
        abs(priorMap.z - current.z) > max(0.015, current.z * 0.025) ||
        length((uv + priorMap.xy - source) * u.timeParams.xy) > 0.75) { return now; }
    old = textureSampleLevel(frontTex, texSampler, uv, 0.0);
  } else {
    old = textureLoad(frontTex, c, 0);
  }
  let delta = abs(now.rgb - old.rgb);
  let change = max(delta.x, max(delta.y, delta.z));
  if (abs(now.a - old.a) > 0.01 || change > 0.08) { return now; }
  var low = now.rgb;
  var high = now.rgb;
  for (var i = 0; i < 4; i++) {
    let dir = array<vec2i, 4>(vec2i(1,0), vec2i(-1,0), vec2i(0,1), vec2i(0,-1))[i];
    let sampleRgb = textureLoad(backTex, clamp(c + dir, vec2i(0), hi), 0).rgb;
    low = min(low, sampleRgb);
    high = max(high, sampleRgb);
  }
  let confidence = invSmooth(0.008, 0.08, change);
  let prior = clamp(old.rgb, low - 0.001, high + 0.001);
  return vec4f(mix(now.rgb, prior, u.airControl.x * confidence), now.a);
}

// Entry 4 (Unified SAM Layer Pass 3): Present single RT or cross-dissolve backRT -> frontRT + interactive 3D cursor light.
fn fsCompositeMain(in: VSOut) -> vec4f {
  let res = u.timeParams.xy;
  let backSample = loadExactTexel(backTex, in.pos.xy);
  let frontDp = frontDepthParams();
  let hasSeg = u.pointerExtra.w > 0.5;
  let ptrActive = clamp(u.pointerParams.z, 0.0, 1.0) > 0.01 && u.pointerParams.w >= 0.5 && u.pointerParams.w <= 1.5;
  if (u.mixParams.w >= 1.5) {
    let fadeMix = clamp(u.mixParams.x, 0.0, 1.0);
    let transMode = i32(round(u.transitionParams.x));
    let backDp = backDepthParams();

    // Slide adjacent frames past a single shutter. Each sample belongs to
    // just one shot, so neither frame is reflected or doubled at the seam.
    if (transMode == 3) {
      let dir = select(-1.0, 1.0, u.transitionParams.y >= 0.0);
      let s = fadeMix * fadeMix * fadeMix * (fadeMix * (fadeMix * 6.0 - 15.0) + 10.0);
      let velocity = 16.0 * fadeMix * fadeMix * (1.0 - fadeMix) * (1.0 - fadeMix);
      let span = min(0.068 * velocity, min(s, 1.0 - s));
      // Narrow shutters need fewer taps. Randomize only when the spacing
      // exceeds the bilinear footprint, using a stable screen-space seed.
      let taps = clamp(ceil(span * res.x), 1.0, 32.0);
      let jitter = mix(0.5, hash21(in.pos.xy), smoothstep(1.0, 2.0, span * res.x / taps));
      var sum = vec3f(0.0);
      var weight = 0.0;
      for (var i = 0; i < i32(taps); i++) {
        let phase = (f32(i) + jitter) * (2.0 / taps) - 1.0;
        let x = in.uv.x + dir * (s + phase * span);
        let w = 1.0 - 0.78 * phase * phase;
        if (x < 0.0 || x >= 1.0) {
          sum += textureSampleLevel(frontTex, texSampler, vec2f(x - dir, in.uv.y), 0.0).rgb * w;
        } else {
          sum += textureSampleLevel(backTex, texSampler, vec2f(x, in.uv.y), 0.0).rgb * w;
        }
        weight += w;
      }
      return vec4f(max(sum / weight, vec3f(0.0)), 1.0);
    }

    let frontSample = loadExactTexel(frontTex, in.pos.xy);
    var backRgb = backSample.rgb;
    var frontRgb = frontSample.rgb;
    let backPx = unpackParallaxAt(backBgTex, in.pos.xy, in.uv, backDp);
    let frontPx = unpackParallaxAt(frontBgTex, in.pos.xy, in.uv, frontDp);
    if (ptrActive) {
      backRgb = applyCursorLight(
        backRgb, in.uv, res, u.texSizes.xy, backDepthTex, backBgTex, backNormalAoTex, backDp, u.backCam, u.camExtra.z, backPx, false, u.camera3dParams.zw
      );
      frontRgb = applyCursorLight(
        frontRgb, in.uv, res, u.texSizes.zw, frontDepthTex, frontBgTex, frontNormalAoTex, frontDp, u.cam, u.camExtra.x, frontPx, hasSeg, u.camera3dParams.xy
      );
    }

    // Mode 1: Depth Dissolve — peels incoming shot from near foreground planes to distant background
    if (transMode == 1) {
      var nearness = 1.0 - in.uv.y * 0.75;
      if (frontDp.hasDepth > 0.5 && frontPx.inside > 0.5) {
        let invSpan = max(1e-4, frontDp.invMax - frontDp.invMin);
        let invZ = 1.0 / max(0.15, frontPx.zScene);
        nearness = clamp((invZ - frontDp.invMin) / invSpan, 0.0, 1.0) * (1.0 - frontPx.skyScene * 0.85);
      } else if (backDp.hasDepth > 0.5 && backPx.inside > 0.5) {
        let invSpan = max(1e-4, backDp.invMax - backDp.invMin);
        let invZ = 1.0 / max(0.15, backPx.zScene);
        nearness = clamp((invZ - backDp.invMin) / invSpan, 0.0, 1.0) * (1.0 - backPx.skyScene * 0.85);
      }
      let p = fadeMix * fadeMix * (3.0 - 2.0 * fadeMix);
      let sweep = 1.16 - p * 1.32;
      let rawAlpha = smoothstep(sweep - 0.16, sweep + 0.16, nearness);
      let effAlpha = mix(rawAlpha, fadeMix, 0.18);
      let edgeBand = 4.0 * rawAlpha * (1.0 - rawAlpha) * sin(fadeMix * 3.14159265);
      let mistVeil = srgbToLinear(vec3f(0.86, 0.91, 0.98)) * (edgeBand * 0.08);
      return vec4f(max(mix(backRgb, frontRgb, clamp(effAlpha, 0.0, 1.0)) + mistVeil, vec3f(0.0)), 1.0);
    }

    // Mode 2: Rack Dissolve — optical bokeh focus pull with gentle highlight halation lift at crossover
    if (transMode == 2) {
      let s = fadeMix * fadeMix * fadeMix * (fadeMix * (fadeMix * 6.0 - 15.0) + 10.0);
      let crossover = sin(fadeMix * 3.14159265);
      let blended = mix(backRgb, frontRgb, s);
      let luma = dot(min(blended, vec3f(2.0)), vec3f(0.2126, 0.7152, 0.0722));
      let halation = max(blended, vec3f(luma)) * (smoothstep(0.28, 0.95, luma) * crossover * 0.12);
      return vec4f(max(blended + halation, vec3f(0.0)), 1.0);
    }

    return vec4f(mix(backRgb, frontRgb, fadeMix), 1.0);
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
  return fsCompositeMain(in);
}
`;

// One-time per-shot GPU prepass shaders for artifact-free 2.5D parallax & zero-cost runtime normals/AO:
// 1) fsRefineDepth: Separable RGB, sky and segment-guided bilateral depth filtering.
// 2) fsBakeNormalAo: Precomputed multi-scale edge-aware view-space normal + 8-direction curvature AO.
// 3) fsBgSeed: Identifies clean background pixels while eroding a safety margin around foreground cliffs.
// 4) fsBgInpaint: Multi-scale depth-respecting background propagation + harmonic relaxation behind silhouettes.
export const WGSL_PREP = WGSL_SHARED_PRIMITIVES + /* wgsl */ `
struct PrepUniforms {
  // x: stride (in target texels), y: mode (0 = fill, 1 = relax), z: invMin, w: invMax
  params: vec4f,
  // x: fPxNorm, y: texW, z: texH, w: hasSceneSeg (0/1)
  geom: vec4f,
};

@group(0) @binding(0) var<uniform> p: PrepUniforms;
@group(0) @binding(1) var prepSampler: sampler;
@group(0) @binding(2) var texA: texture_2d<f32>;
@group(0) @binding(3) var texB: texture_2d<f32>;
@group(0) @binding(4) var texC: texture_2d<f32>;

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
  return vec2f(dot(px.rg, RG8_DECODE), px.b);
}

fn decodeRefinedUv(tex: texture_2d<f32>, uv: vec2f, dims: vec2i) -> f32 {
  let c = clamp(vec2i(clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(dims)), vec2i(0), dims - vec2i(1));
  return dot(textureLoad(tex, c, 0).rg, RG8_DECODE);
}

fn encodeDepthOut(d: f32, sky: f32) -> vec4f {
  let q = clamp(round(clamp(d, 0.0, 1.0) * 65535.0), 0.0, 65535.0);
  let hi = floor(q * (1.0 / 256.0));
  let lo = q - hi * 256.0;
  return vec4f(hi * (1.0 / 255.0), lo * (1.0 / 255.0), clamp(sky, 0.0, 1.0), 1.0);
}

fn encodeBgAlpha(d: f32) -> f32 {
  // Alpha 0/255 = outer halo hole, 1/255 = strictly-deeper foreground occluder hole, 2..255 = valid background depth.
  return (2.0 + clamp(round(clamp(d, 0.0, 1.0) * 253.0), 0.0, 253.0)) * (1.0 / 255.0);
}

fn decodeBgAlpha(a: f32) -> f32 {
  return clamp((round(a * 255.0) - 2.0) * (1.0 / 253.0), 0.0, 1.0);
}

// Extract alpha on upload, then filter the single-channel intermediate vertically.
@fragment
fn fsMask(in: VSOut) -> @location(0) f32 {
  let horizontal = p.params.y < 0.5;
  let axis = select(vec2f(0.0, 1.0), vec2f(1.0, 0.0), horizontal);
  let sigma = p.params.x;
  let radius = min(24, i32(ceil(sigma * 3.0)));
  let delta = axis / vec2f(textureDimensions(texA));
  var sum = 0.0;
  var total = 0.0;
  for (var i = -radius; i <= radius; i++) {
    let texel = textureSampleLevel(texA, prepSampler, in.uv + delta * f32(i), 0.0);
    let weight = exp(-0.5 * f32(i * i) / max(0.001, sigma * sigma));
    sum += select(texel.r, texel.a, horizontal) * weight;
    total += weight;
  }
  return sum / total;
}

// Two separable joint-bilateral passes. The intermediate retains packed RG8 depth and sky.
override DEPTH_AXIS: u32 = 0u;

@fragment
fn fsRefineDepth(in: VSOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(texB));
  let invDims = 1.0 / vec2f(dims);
  let coord = clamp(vec2i(in.uv * vec2f(dims)), vec2i(0), dims - vec2i(1));
  let axis = select(vec2i(1, 0), vec2i(0, 1), DEPTH_AXIS == 1u);
  let center = decodeDepthCoord(texB, coord, dims);
  let uv = (vec2f(coord) + 0.5) * invDims;
  let color = textureSampleLevel(texA, prepSampler, uv, 0.0).rgb;
  let hasSeg = p.geom.w > 0.5;
  var seg = 0.0;
  if (hasSeg) { seg = textureSampleLevel(texC, prepSampler, uv, 0.0).b; }
  var sum = center.x;
  var weights = 1.0;
  for (var i = -4; i <= 4; i++) {
    if (i == 0) { continue; }
    let q = clamp(coord + axis * i, vec2i(0), dims - vec2i(1));
    let tap = decodeDepthCoord(texB, q, dims);
    let sampleUv = (vec2f(q) + 0.5) * invDims;
    let dc = (textureSampleLevel(texA, prepSampler, sampleUv, 0.0).rgb - color) / 0.085;
    let dz = (tap.x - center.x) / 0.011;
    var cost = dot(dc, dc) + dz * dz + 0.22 * f32(i * i) + 12.0 * abs(tap.y - center.y);
    if (hasSeg) {
      cost += 12.0 * abs(textureSampleLevel(texC, prepSampler, sampleUv, 0.0).b - seg);
    }
    let w = exp(-cost);
    sum += tap.x * w;
    weights += w;
  }
  return encodeDepthOut(sum / weights, center.y);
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
// (texB = refined RG8+sky depth, optional texC = MoGe-3 RGB8 normal when p.params.x > 0.5).
// Encoded as (nx*0.5+0.5, ny*0.5+0.5, clamp(-nz, 0, 1), ao).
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
  let s2 = vec2f(4.2) / texSize;
  let zCard2 = vec4f(
    prepDepthMeters(texB, uv - vec2f(s2.x, 0.0), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv + vec2f(s2.x, 0.0), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv - vec2f(0.0, s2.y), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv + vec2f(0.0, s2.y), dDims, invMin, invSpan)
  );

  let p0 = prepUnproject(uv, z0, texSize, invFPx);
  let s1 = vec2f(1.8) / texSize;
  let zCard1 = vec4f(
    prepDepthMeters(texB, uv - vec2f(s1.x, 0.0), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv + vec2f(s1.x, 0.0), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv - vec2f(0.0, s1.y), dDims, invMin, invSpan),
    prepDepthMeters(texB, uv + vec2f(0.0, s1.y), dDims, invMin, invSpan)
  );
  let n1 = prepEdgeNormal(uv, p0, z0, s1, zCard1, texSize, invFPx, vec3f(0.0, 0.0, -1.0));
  let n2 = prepEdgeNormal(uv, p0, z0, s2, zCard2, texSize, invFPx, n1);
  let maxJump = max(max(abs(zCard2.y - z0), abs(zCard2.x - z0)), max(abs(zCard2.w - z0), abs(zCard2.z - z0))) / max(0.35, z0);
  let wideWeight = 0.55 * (1.0 - smoothstep(0.14, 0.42, maxJump));
  var nDepth = normalize(mix(n1, n2, wideWeight));
  if (nDepth.z > 0.0) { nDepth = -nDepth; }

  var n = nDepth;
  if (p.params.x > 0.5) {
    // 4-tap alpha-weighted bilinear lookup prevents masked/premultiplied texels (alpha == 0) from corrupting
    // silhouette normals and blends masked floors/water/sky seamlessly back to Depth Pro 2 geometry normals.
    let nDims = vec2i(textureDimensions(texC));
    let st = clamp(uv, vec2f(0.0), vec2f(1.0)) * vec2f(nDims) - vec2f(0.5);
    let base = floor(st);
    let f = clamp(st - base, vec2f(0.0), vec2f(1.0));
    let maxC = max(vec2i(0), nDims - vec2i(1));
    let i0 = clamp(vec2i(base), vec2i(0), maxC);
    let i1 = clamp(i0 + vec2i(1), vec2i(0), maxC);
    let t00 = textureLoad(texC, i0, 0);
    let t10 = textureLoad(texC, vec2i(i1.x, i0.y), 0);
    let t01 = textureLoad(texC, vec2i(i0.x, i1.y), 0);
    let t11 = textureLoad(texC, i1, 0);
    let w00 = (1.0 - f.x) * (1.0 - f.y) * t00.a;
    let w10 = f.x * (1.0 - f.y) * t10.a;
    let w01 = (1.0 - f.x) * f.y * t01.a;
    let w11 = f.x * f.y * t11.a;
    let mogeCov = clamp(w00 + w10 + w01 + w11, 0.0, 1.0);
    if (mogeCov > 1e-4) {
      let rawRgb = (t00.rgb * w00 + t10.rgb * w10 + t01.rgb * w01 + t11.rgb * w11) / mogeCov;
      let decoded = vec3f(rawRgb.x * 2.0 - 1.0, rawRgb.y * 2.0 - 1.0, -max(0.001, rawRgb.z));
      let nLen = length(decoded);
      if (nLen > 1e-5) {
        let nMoge = decoded / nLen;
        let blended = mix(nDepth, nMoge, mogeCov);
        let bLen = length(blended);
        n = select(nDepth, blended / bLen, bLen > 1e-5);
      }
    }
  }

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

// Cache separate masks for the moving cutout (G) and source removal (B).
// R holds premultiplied plane depth. Use raw depth before SAM refinement
// so a gap between fingers and a held prop retains independent evidence.
fn actorAt(q: vec2f) -> vec2f {
  let s = textureSampleLevel(texA, prepSampler, q, 0.0);
  let a = clamp(s.g + s.b - s.a, 0.0, 1.0);
  return vec2f(s.r / max(s.a, 0.001), a);
}

@fragment
fn fsActorMatte(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;
  let center = actorAt(uv);
  if (center.y > 0.995) { return vec4f(center.x, 1.0, 1.0, 1.0); }
  let dims = vec2f(textureDimensions(texA));
  let edge = max(3.0, max(dims.x, dims.y) * 0.009);
  let raw = decodeRefinedUv(texB, uv, vec2i(textureDimensions(texB)));
  let hasPlate = textureDimensions(texC).x > 1u;
  let plate = textureSampleLevel(texC, prepSampler, uv, 0.0).a;
  var erase = center.y;
  // Search opposing sides of a cutout. A gap at the actor's depth
  // belongs to that actor only when both sides agree on the plane.
  for (var axis = 0; axis < 4; axis++) {
    let dir = PREP_BG_DIRS[axis * 2] / dims;
    var pos = vec2f(0.0);
    var neg = vec2f(0.0);
    for (var j = 0; j < 6; j++) {
      let radius = edge * select(0.25 * f32(j + 1), exp2(f32(j) - 3.0), j >= 4);
      if (pos.y < 0.5) { pos = actorAt(uv + dir * radius); }
      if (neg.y < 0.5) { neg = actorAt(uv - dir * radius); }
      let near = max(pos.y, neg.y);
      erase = max(erase, near * (1.0 - smoothstep(0.35, 1.35, radius / edge)));
      if (min(pos.y, neg.y) > 0.5) {
        if (abs(pos.x - neg.x) < 0.003 && abs(raw - pos.x) <= 0.15 && raw > 0.08) {
          return vec4f(pos.x, 1.0, 1.0, 1.0);
        }
        break;
      }
      if (j >= 3 && raw < 0.08) { break; }
    }
  }
  // Preserve the visible silhouette. Only the removal mask extends
  // beyond it, fading out across the plate's padded inpaint border.
  let guard = select(erase, erase * mix(0.65, 1.0, plate), hasPlate);
  return vec4f(center.x * center.y, center.y, max(center.y, guard), 1.0);
}

// Pass 2: texA = still RGB, texB = refined depth, texC = actor matte
// when geom.w is 2, otherwise the optional unmodified SAM scene map.
// Pure Depth + Normal LDI background seed (texA = still RGB, texB = refinedDepth, texC = normalAo).
// Tight 2.5px discontinuity cut clears only the anti-aliased foreground edge fringe while preserving 100% crisp background.
@fragment
fn fsBgSeed(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;
  let dDims = vec2i(textureDimensions(texB));
  let dTexel = vec2f(1.0) / vec2f(dDims);
  let maxDim = f32(max(dDims.x, dDims.y));
  let cD = decodeRefinedUv(texB, uv, dDims);
  let cRgb = textureSampleLevel(texA, prepSampler, uv, 0.0).rgb;
  let cN = normalize(textureSampleLevel(texC, prepSampler, uv, 0.0).rgb * 2.0 - vec3f(1.0) + vec3f(0.0, 0.0, 1e-4));

  // rHalo (~6px) clears 100% of RGB-vs-depth anti-aliased hair wisps & finger fringes on the far side;
  // rWide (~46px) ensures NO foreground interior pixel (e.g. inside Haruki's head or Elena's arm) ever seeds into bgTex!
  let rHalo = max(5.5, maxDim * 0.0042);
  let rMid = max(10.0, maxDim * 0.0095);
  let rFar = max(20.0, maxDim * 0.0190);
  let rWide = max(32.0, maxDim * 0.0320);

  var nearMaxD = cD;
  var minNearD = cD;
  var minD = cD;
  var maxNormJump = 0.0;
  var bgSupport: i32 = 0;

  for (var i: i32 = 0; i < 8; i++) {
    let dir = PREP_BG_DIRS[i];
    let uvHalf = clamp(uv + dir * (rHalo * 0.5) * dTexel, vec2f(0.0), vec2f(1.0));
    let uvHalo = clamp(uv + dir * rHalo * dTexel, vec2f(0.0), vec2f(1.0));
    let uvMid = clamp(uv + dir * rMid * dTexel, vec2f(0.0), vec2f(1.0));
    let uvFar = clamp(uv + dir * rFar * dTexel, vec2f(0.0), vec2f(1.0));
    let uvWide = clamp(uv + dir * rWide * dTexel, vec2f(0.0), vec2f(1.0));
    let dHalf = decodeRefinedUv(texB, uvHalf, dDims);
    let dHalo = decodeRefinedUv(texB, uvHalo, dDims);
    let dMid = decodeRefinedUv(texB, uvMid, dDims);
    let dFar = decodeRefinedUv(texB, uvFar, dDims);
    let dWide = decodeRefinedUv(texB, uvWide, dDims);
    let nHalo = normalize(textureSampleLevel(texC, prepSampler, uvHalo, 0.0).rgb * 2.0 - vec3f(1.0) + vec3f(0.0, 0.0, 1e-4));
    maxNormJump = max(maxNormJump, 1.0 - clamp(dot(cN, nHalo), -1.0, 1.0));
    nearMaxD = max(nearMaxD, max(dHalf, dHalo));
    minNearD = min(minNearD, min(dHalf, dHalo));
    minD = min(minD, min(min(dHalf, dHalo), min(dMid, min(dFar, dWide))));
    if (dMid <= cD + 0.032) {
      bgSupport += 1;
    }
  }

  let occludesDeeper = (cD - minD) > 0.045 || ((cD - minNearD) > 0.026 && maxNormJump > 0.55);
  let inFgHalo = (nearMaxD - cD) > 0.042 && bgSupport >= 2;
  if (occludesDeeper) {
    // Store clean black RGB with alpha = 1/255 deeper-only tag so fsBgInpaint fills strictly from far-side pixels.
    return vec4f(0.0, 0.0, 0.0, 1.0 / 255.0);
  }
  if (inFgHalo) {
    return vec4f(0.0, 0.0, 0.0, 0.0);
  }
  return vec4f(cRgb, encodeBgAlpha(cD));
}

// Pass 3+: 63px multi-scale depth-respecting background propagation & dual-stage harmonic relaxation
// (texA = current bgPing RGBA, texB = refinedDepth).
@fragment
fn fsBgInpaint(in: VSOut) -> @location(0) vec4f {
  let bgDims = vec2i(textureDimensions(texA));
  let dDims = vec2i(textureDimensions(texB));
  let coord = clamp(vec2i(floor(in.uv * vec2f(bgDims))), vec2i(0), bgDims - vec2i(1));
  let cur = textureLoad(texA, coord, 0);
  let uv = (vec2f(coord) + vec2f(0.5)) / vec2f(bgDims);
  let dOrig = decodeRefinedUv(texB, uv, dDims);
  let s = max(1, i32(round(p.params.x)));

  // Relax pass: gently smooth only filled/halo pixels using same-layer clean background neighbors,
  // and edge-extend RGB into 1-texel boundary holes to prevent dark bilinear fringes.
  if (p.params.y >= 0.5) {
    if (cur.a <= 0.006) {
      var borderRgb = vec3f(0.0);
      var borderW = 0.0;
      for (var i: i32 = 0; i < 8; i++) {
        let n = textureLoad(texA, clamp(coord + PREP_RING_DIRS[i] * s, vec2i(0), bgDims - vec2i(1)), 0);
        if (n.a > 0.006) {
          borderRgb += n.rgb * PREP_DIR_WEIGHTS[i];
          borderW += PREP_DIR_WEIGHTS[i];
        }
      }
      if (borderW > 0.0) {
        return vec4f(borderRgb / borderW, 0.0);
      }
      return vec4f(0.0);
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
    var rgbSum = cur.rgb * 1.35;
    var dSum = curD * 1.35;
    var wSum = 1.35;
    for (var i: i32 = 0; i < 8; i++) {
      let n = textureLoad(texA, clamp(coord + PREP_RING_DIRS[i] * s, vec2i(0), bgDims - vec2i(1)), 0);
      if (n.a > 0.006) {
        let nD = decodeBgAlpha(n.a);
        if (abs(nD - curD) < 0.070) {
          // Relax holes within a surface without smearing a high-contrast
          // background seam or averaging the depths of two distant layers.
          let colorDelta = n.rgb - cur.rgb;
          let edge = 1.0 / (1.0 + 12.0 * dot(colorDelta, colorDelta));
          let w = PREP_DIR_WEIGHTS[i] * edge * (1.0 - smoothstep(0.015, 0.070, abs(nD - curD)));
          rgbSum += n.rgb * w;
          dSum += nD * w;
          wSum += w;
        }
      }
    }
    var color = rgbSum / wSum;
    // On the final relaxation only, replace hidden color where the plate
    // has support. A transparent dummy texture preserves standard fill.
    if (s == 1 && textureDimensions(texC).x > 1u) {
      let plate = textureSampleLevel(texC, prepSampler, uv, 0.0);
      color = mix(color, plate.rgb, plate.a);
    }
    return vec4f(color, encodeBgAlpha(dSum / wSum));
  }

  // Fill pass: never overwrite already valid clean background.
  if (cur.a > 0.006) {
    return cur;
  }

  // Foreground occluder holes (alpha == 1/255) MUST ONLY accept strictly deeper background (never foreground interiors!).
  let mustBeDeeper = cur.a > 0.002;
  var nBuf: array<vec4f, 8>;
  var nDepths: array<f32, 8>;
  var minDeeperD = 2.0;
  var minAnyD = 2.0;
  for (var i: i32 = 0; i < 8; i++) {
    let n = textureLoad(texA, clamp(coord + PREP_RING_DIRS[i] * s, vec2i(0), bgDims - vec2i(1)), 0);
    nBuf[i] = n;
    if (n.a > 0.006) {
      let nD = decodeBgAlpha(n.a);
      nDepths[i] = nD;
      if (nD < dOrig - 0.040) {
        minDeeperD = min(minDeeperD, nD);
      }
      if (!mustBeDeeper && nD <= dOrig + 0.040) {
        minAnyD = min(minAnyD, nD);
      }
    } else {
      nDepths[i] = -1.0;
    }
  }

  let useDeeper = mustBeDeeper || (minDeeperD <= 1.5);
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
      let ok = select(nD <= dOrig + 0.040, nD < dOrig - 0.040, useDeeper);
      if (ok) {
        // Propagate a single far surface across the reveal. Keep close
        // depth variations but reject foreground fragments at large strides.
        let gap = max(0.0, nD - targetMin);
        let w = PREP_DIR_WEIGHTS[i] * exp(-gap * 14.0) * (1.0 - smoothstep(0.035, 0.10, gap));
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

// 13-tap Jimenez downsample with Karis firefly suppression and soft-knee bright-pass on pass 0.
@fragment
fn fsBloomDown(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;
  let tx = p.params.xy;
  let thresh = p.params.z;
  let knee = p.params.w;

  let a = max(textureSampleLevel(texA, prepSampler, uv + vec2f(-2.0, -2.0) * tx, 0.0).rgb, vec3f(0.0));
  let b = max(textureSampleLevel(texA, prepSampler, uv + vec2f( 0.0, -2.0) * tx, 0.0).rgb, vec3f(0.0));
  let c = max(textureSampleLevel(texA, prepSampler, uv + vec2f( 2.0, -2.0) * tx, 0.0).rgb, vec3f(0.0));
  let d = max(textureSampleLevel(texA, prepSampler, uv + vec2f(-1.0, -1.0) * tx, 0.0).rgb, vec3f(0.0));
  let e = max(textureSampleLevel(texA, prepSampler, uv + vec2f( 1.0, -1.0) * tx, 0.0).rgb, vec3f(0.0));
  let f = max(textureSampleLevel(texA, prepSampler, uv + vec2f(-2.0,  0.0) * tx, 0.0).rgb, vec3f(0.0));
  let g = max(textureSampleLevel(texA, prepSampler, uv, 0.0).rgb, vec3f(0.0));
  let h = max(textureSampleLevel(texA, prepSampler, uv + vec2f( 2.0,  0.0) * tx, 0.0).rgb, vec3f(0.0));
  let i = max(textureSampleLevel(texA, prepSampler, uv + vec2f(-1.0,  1.0) * tx, 0.0).rgb, vec3f(0.0));
  let j = max(textureSampleLevel(texA, prepSampler, uv + vec2f( 1.0,  1.0) * tx, 0.0).rgb, vec3f(0.0));
  let k = max(textureSampleLevel(texA, prepSampler, uv + vec2f(-2.0,  2.0) * tx, 0.0).rgb, vec3f(0.0));
  let l = max(textureSampleLevel(texA, prepSampler, uv + vec2f( 0.0,  2.0) * tx, 0.0).rgb, vec3f(0.0));
  let m = max(textureSampleLevel(texA, prepSampler, uv + vec2f( 2.0,  2.0) * tx, 0.0).rgb, vec3f(0.0));

  var outCol: vec3f;
  if (thresh > 0.0) {
    let ta = prepBloomThresh(a, thresh, knee);
    let tb = prepBloomThresh(b, thresh, knee);
    let tc = prepBloomThresh(c, thresh, knee);
    let td = prepBloomThresh(d, thresh, knee);
    let te = prepBloomThresh(e, thresh, knee);
    let tf = prepBloomThresh(f, thresh, knee);
    let tg = prepBloomThresh(g, thresh, knee);
    let th = prepBloomThresh(h, thresh, knee);
    let ti = prepBloomThresh(i, thresh, knee);
    let tj = prepBloomThresh(j, thresh, knee);
    let tk = prepBloomThresh(k, thresh, knee);
    let tl = prepBloomThresh(l, thresh, knee);
    let tm = prepBloomThresh(m, thresh, knee);
    let g0 = prepKarisBox(td, te, ti, tj);
    let g1 = prepKarisBox(ta, tb, tf, tg);
    let g2 = prepKarisBox(tb, tc, tg, th);
    let g3 = prepKarisBox(tf, tg, tk, tl);
    let g4 = prepKarisBox(tg, th, tl, tm);
    outCol = g0 * 0.5 + (g1 + g2 + g3 + g4) * 0.125;
  } else {
    outCol = g * 0.125 + (a + c + k + m) * 0.03125 + (b + f + h + l) * 0.0625 + (d + e + i + j) * 0.125;
  }
  return vec4f(max(outCol, vec3f(0.0)), 1.0);
}

// 9-tap tent filter upsample (accumulates in-place via hardware additive blend).
@fragment
fn fsBloomUp(in: VSOut) -> @location(0) vec4f {
  let uv = in.uv;
  let r = p.params.xy * p.params.z;
  let w = p.params.w;
  var acc = textureSampleLevel(texA, prepSampler, uv, 0.0).rgb * 4.0;
  acc += (textureSampleLevel(texA, prepSampler, uv + vec2f(-r.x, 0.0), 0.0).rgb
        + textureSampleLevel(texA, prepSampler, uv + vec2f( r.x, 0.0), 0.0).rgb
        + textureSampleLevel(texA, prepSampler, uv + vec2f(0.0, -r.y), 0.0).rgb
        + textureSampleLevel(texA, prepSampler, uv + vec2f(0.0,  r.y), 0.0).rgb) * 2.0;
  acc += textureSampleLevel(texA, prepSampler, uv + vec2f(-r.x, -r.y), 0.0).rgb
       + textureSampleLevel(texA, prepSampler, uv + vec2f( r.x, -r.y), 0.0).rgb
       + textureSampleLevel(texA, prepSampler, uv + vec2f(-r.x,  r.y), 0.0).rgb
       + textureSampleLevel(texA, prepSampler, uv + vec2f( r.x,  r.y), 0.0).rgb;
  return vec4f(max(acc * (w / 16.0), vec3f(0.0)), 1.0);
}

// Final combine: HDR linear scene + multi-scale bloom -> filmic shoulder tone-map -> sRGB -> dither.
@fragment
fn fsPostPresent(in: VSOut) -> @location(0) vec4f {
  let dims = vec2i(textureDimensions(texA));
  let coord = clamp(vec2i(in.pos.xy), vec2i(0), dims - vec2i(1));
  let scene = textureLoad(texA, coord, 0);
  var lin = max(scene.rgb, vec3f(0.0));
  if (p.params.x > 0.0) {
    lin += max(textureSampleLevel(texB, prepSampler, in.uv, 0.0).rgb, vec3f(0.0)) * p.params.x;
  }
  let mapped = linearToSrgb(tonemapHdr(lin));
  let f = floor(max(0.0, p.params.z) * 24.0);
  let o = vec2f(fract(f * 0.61803) * 97.0, fract(f * 0.38197) * 61.0);
  let n = hash21(in.pos.xy + o) + hash21(in.pos.xy.yx + o.yx + vec2f(31.7, 11.3)) - 1.0;
  let dMask = step(vec3f(1e-4), mapped);
  let outRgb = clamp(mapped + dMask * (n * (1.0 / 255.0) * scene.a), vec3f(0.0), vec3f(scene.a));
  return vec4f(outRgb, scene.a);
}
`;

export const WGSL = [
  WGSL_SHARED_PRIMITIVES,
  WGSL_UNIFORMS_AND_COMMON,
  WGSL_DEPTH_AND_GEOMETRY,
  WGSL_PARTICLES_AND_OPTICS,
  WGSL_LAYER_RENDERER,
  WGSL_ENTRY_POINTS,
].join("\n");
